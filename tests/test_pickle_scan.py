"""Security and false-positive tests for mlaudit.scanners.pickle_scan."""

from __future__ import annotations

import inspect
import pickle
import struct

import pytest

from mlaudit.demo_fixtures import (
    build_benign_pickle_bytes,
    build_benign_pytorch_data_pkl,
    build_obfuscated_pickle_bytes,
    build_poisoned_pickle_bytes,
)
from mlaudit.models import ScanPolicy, Severity
from mlaudit.scanners import pickle_scan
from mlaudit.scanners.pickle_scan import scan_pickle_bytes


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return b"\x8c" + bytes([len(raw)]) + raw


def test_pickle_scanner_source_never_imports_or_executes_pickle() -> None:
    src = inspect.getsource(pickle_scan)
    assert "import pickle\n" not in src
    assert "pickle.loads" not in src
    assert "pickle.load(" not in src
    assert "Unpickler" not in src


@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4, 5])
def test_benign_pickles_across_all_protocols_produce_zero_findings(protocol: int) -> None:
    payload = pickle.dumps(
        {"model": "resnet", "epochs": 10, "metrics": [0.91, 0.94], "flags": (True, None)},
        protocol=protocol,
    )
    findings = scan_pickle_bytes(payload, f"benign_p{protocol}.pkl")
    assert findings == []


def test_benign_pytorch_state_dict_zero_findings_even_strict() -> None:
    payload = build_benign_pytorch_data_pkl()
    findings = scan_pickle_bytes(payload, "data.pkl", policy=ScanPolicy(strict=True))
    assert findings == []


def test_benign_numpy_reconstruct_zero_findings() -> None:
    payload = (
        b"\x80\x04"
        + _s("numpy.core.multiarray")
        + _s("_reconstruct")
        + b"\x93"
        + _s("numpy")
        + _s("ndarray")
        + b"\x93"
        + b"K\x00\x85C\x01b\x87R"
        + _s("numpy")
        + _s("dtype")
        + b"\x93"
        + _s("f4")
        + b"\x89\x88\x87Rb."
    )
    findings = scan_pickle_bytes(payload, "array.pkl", policy=ScanPolicy(strict=True))
    assert findings == []


def test_protocol0_global_os_system_caught() -> None:
    payload = b"cos\nsystem\n(S'id'\ntR."
    findings = scan_pickle_bytes(payload, "p0_rce.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_protocol0_inst_posix_system_caught() -> None:
    payload = b"(S'id'\niposix\nsystem\n."
    findings = scan_pickle_bytes(payload, "p0_inst.pkl")
    assert any(
        f.rule_id == "MLA-PKL-001"
        and f.severity is Severity.CRITICAL
        and "INST" in f.message
        for f in findings
    )


def test_protocol2_global_subprocess_popen_caught() -> None:
    payload = b"\x80\x02csubprocess\nPopen\n]U\x02ida\x85R."
    findings = scan_pickle_bytes(payload, "p2_subproc.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_protocol4_stack_global_os_system_caught() -> None:
    findings = scan_pickle_bytes(build_poisoned_pickle_bytes(), "p4_rce.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_protocol5_frame_and_builtins_exec_caught() -> None:
    body = _s("builtins") + _s("exec") + b"\x93" + _s("import os") + b"\x85R."
    payload = b"\x80\x05\x95" + struct.pack("<Q", len(body)) + body
    findings = scan_pickle_bytes(payload, "p5_exec.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_memo_indirected_stack_global_caught() -> None:
    findings = scan_pickle_bytes(build_obfuscated_pickle_bytes(), "memo_eval.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_dynamic_string_reconstruction_stack_global_bypass_caught() -> None:
    # Simulates reconstructing module/name via codecs.decode -> REDUCE -> STACK_GLOBAL
    payload = (
        b"\x80\x04"
        + _s("codecs")
        + _s("decode")
        + b"\x93"
        + _s("bf")
        + _s("rot_13")
        + b"\x86R"  # dynamic module result
        + _s("system")
        + b"\x93"  # STACK_GLOBAL with dynamic module
        + _s("id")
        + b"\x85R."
    )
    findings = scan_pickle_bytes(payload, "bypass_stack_global.pkl")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-PKL-001" in rule_ids
    assert "MLA-PKL-003" in rule_ids


def test_operator_attrgetter_chain_caught() -> None:
    # operator.attrgetter('system') -> REDUCE returns dynamic callable -> second REDUCE
    payload = (
        b"\x80\x04"
        + _s("operator")
        + _s("attrgetter")
        + b"\x93"
        + _s("system")
        + b"\x85R"  # returns attrgetter('system') -> _Dynamic
        + _s("id")
        + b"\x85R."  # invokes _Dynamic via REDUCE -> MLA-PKL-004
    )
    findings = scan_pickle_bytes(payload, "attrgetter.pkl")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-PKL-001" in rule_ids
    assert "MLA-PKL-004" in rule_ids


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("nt", "system"),
        ("builtins", "__import__"),
        ("builtins", "compile"),
        ("builtins", "getattr"),
        ("importlib", "import_module"),
        ("sys", "exit"),
        ("shutil", "rmtree"),
        ("socket", "create_connection"),
        ("http.client", "HTTPConnection"),
        ("urllib.request", "urlopen"),
        ("webbrowser", "open"),
        ("ctypes", "CDLL"),
        ("pty", "spawn"),
        ("commands", "getoutput"),
        ("runpy", "run_module"),
        ("marshal", "loads"),
        ("codecs", "decode"),
        ("pip", "main"),
        ("torch.hub", "load"),
        ("pydoc", "locate"),
        ("uuid", "_get_command_stdout"),
    ],
)
def test_dangerous_modules_and_callables_catalog(module: str, name: str) -> None:
    payload = b"\x80\x04" + _s(module) + _s(name) + b"\x93)R."
    findings = scan_pickle_bytes(payload, f"cat_{module}_{name}.pkl")
    assert any(f.rule_id == "MLA-PKL-001" and f.severity is Severity.CRITICAL for f in findings)


def test_newobj_and_newobj_ex_and_obj_dynamic_caught() -> None:
    # NEWOBJ on dangerous class + OBJ on dynamic callable
    p_newobj = b"\x80\x04" + _s("subprocess") + _s("Popen") + b"\x93)\x81."
    f1 = scan_pickle_bytes(p_newobj, "newobj.pkl")
    assert any(f.rule_id == "MLA-PKL-001" for f in f1)

    p_newobj_ex = b"\x80\x04" + _s("builtins") + _s("getattr") + b"\x93)}R)} \x92.".replace(
        b" ", b""
    )
    f2 = scan_pickle_bytes(p_newobj_ex, "newobj_ex.pkl")
    assert any(f.rule_id == "MLA-PKL-004" for f in f2)

    p_obj = b"\x80\x04(" + _s("builtins") + _s("getattr") + b"\x93)R\x6f."
    f3 = scan_pickle_bytes(p_obj, "obj.pkl")
    assert any(f.rule_id == "MLA-PKL-004" for f in f3)


def test_build_mutating_global_and_dunder_injection_caught() -> None:
    # BUILD directly on imported global (classic builtins/sys overwrite)
    p_global_build = b"\x80\x04" + _s("builtins") + _s("object") + b"\x93}" + _s("x") + b"K\x01sb."
    f1 = scan_pickle_bytes(p_global_build, "build_global.pkl")
    assert any(f.rule_id == "MLA-PKL-006" and f.severity is Severity.CRITICAL for f in f1)

    # BUILD injecting __reduce__ into an object instance
    p_dunder = (
        b"\x80\x04"
        + _s("collections")
        + _s("OrderedDict")
        + b"\x93)R}"
        + _s("__reduce__")
        + b"K\x01sb."
    )
    f2 = scan_pickle_bytes(p_dunder, "build_dunder.pkl")
    assert any(f.rule_id == "MLA-PKL-006" and f.severity is Severity.CRITICAL for f in f2)


def test_ext_opcodes_flagged_high() -> None:
    payload = b"\x80\x04\x82\x01."
    findings = scan_pickle_bytes(payload, "ext1.pkl")
    assert any(f.rule_id == "MLA-PKL-007" and f.severity is Severity.HIGH for f in findings)


def test_malformed_truncated_and_empty_streams_fail_closed() -> None:
    # Empty
    f_empty = scan_pickle_bytes(b"", "empty.pkl")
    assert any(f.rule_id == "MLA-PKL-008" for f in f_empty)

    # Missing STOP
    f_nostop = scan_pickle_bytes(b"\x80\x04K\x2a", "nostop.pkl")
    assert any(f.rule_id == "MLA-PKL-009" and f.severity is Severity.HIGH for f in f_nostop)

    # Truncated BINUNICODE payload
    f_trunc = scan_pickle_bytes(b"\x80\x04\x8c\x20short", "trunc.pkl")
    assert any(f.rule_id == "MLA-PKL-008" and f.severity is Severity.CRITICAL for f in f_trunc)

    # Invalid opcode byte
    f_badop = scan_pickle_bytes(b"\x80\x04\xff.", "badop.pkl")
    assert any(f.rule_id == "MLA-PKL-008" and f.severity is Severity.CRITICAL for f in f_badop)


def test_concatenated_multi_stream_pickle_smuggling_caught() -> None:
    smuggled = build_benign_pickle_bytes(2) + build_poisoned_pickle_bytes()
    findings = scan_pickle_bytes(smuggled, "smuggled.pkl")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-PKL-010" in rule_ids
    assert "MLA-PKL-001" in rule_ids


def test_opcode_limit_dos_protection_fails_closed() -> None:
    payload = build_benign_pickle_bytes(num_items=40)
    policy = ScanPolicy(max_pickle_ops=15)
    findings = scan_pickle_bytes(payload, "dos.pkl", policy=policy)
    assert any(f.rule_id == "MLA-PKL-008" and f.severity is Severity.HIGH for f in findings)


def test_unlisted_callable_strict_vs_allowlist() -> None:
    payload = b"\x80\x04" + _s("my_custom_ml") + _s("CustomLayer") + b"\x93)R."
    default_findings = scan_pickle_bytes(payload, "custom.pkl")
    assert len(default_findings) == 1
    assert default_findings[0].severity is Severity.LOW

    strict_findings = scan_pickle_bytes(payload, "custom.pkl", policy=ScanPolicy(strict=True))
    assert len(strict_findings) == 1
    assert strict_findings[0].severity is Severity.MEDIUM

    allowed_policy = ScanPolicy(
        strict=True,
        allowed_pickle_globals=frozenset({"my_custom_ml.CustomLayer"}),
    )
    assert scan_pickle_bytes(payload, "custom.pkl", policy=allowed_policy) == []
