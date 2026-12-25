"""Security and parser integrity tests for mlaudit.scanners.gguf_scan."""

from __future__ import annotations

import struct

import pytest

from mlaudit.demo_fixtures import build_benign_gguf_bytes, build_ssti_gguf_bytes
from mlaudit.models import ScanPolicy, Severity
from mlaudit.scanners.gguf_scan import scan_gguf_bytes


def _gstr(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, val: str) -> bytes:
    return _gstr(key) + struct.pack("<I", 8) + _gstr(val)


def _kv_str_array(key: str, items: list[str]) -> bytes:
    body = b"".join(_gstr(i) for i in items)
    return _gstr(key) + struct.pack("<IIQ", 9, 8, len(items)) + body


def _make_gguf(kvs: list[bytes], version: int = 3, tensor_count: int = 0) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, tensor_count, len(kvs)) + b"".join(kvs)


def test_benign_gguf_v2_and_v3_with_vocab_tokens_zero_false_positives() -> None:
    assert scan_gguf_bytes(build_benign_gguf_bytes(), "clean_v3.gguf") == []

    # Vocabulary tokens legitimately include English words like 'import', 'eval', 'subprocess'
    v2_with_vocab = _make_gguf(
        [
            _kv_str("general.architecture", "llama"),
            _kv_str_array(
                "tokenizer.ggml.tokens",
                ["hello", "import", "eval", "exec", "subprocess", "__init__", "../"],
            ),
            _kv_str(
                "tokenizer.chat_template",
                (
                    "{% set ns = namespace(has_sys=false) %}"
                    "{% for m in messages %}{{ m.content }}{% endfor %}"
                ),
            ),
        ],
        version=2,
    )
    assert scan_gguf_bytes(v2_with_vocab, "clean_v2_vocab.gguf") == []


def test_invalid_magic_truncated_and_unsupported_version() -> None:
    assert any(f.rule_id == "MLA-GGUF-001" for f in scan_gguf_bytes(b"GGUF\x03", "short.gguf"))
    assert any(
        f.rule_id == "MLA-GGUF-001" for f in scan_gguf_bytes(b"NOPE" + b"\x00" * 24, "bad.gguf")
    )
    assert any(
        f.rule_id == "MLA-GGUF-001" for f in scan_gguf_bytes(_make_gguf([], version=1), "v1.gguf")
    )
    assert any(
        f.rule_id == "MLA-GGUF-001" for f in scan_gguf_bytes(_make_gguf([], version=99), "v99.gguf")
    )


def test_dos_caps_tensor_count_kv_count_and_array_count() -> None:
    huge_tensors = b"GGUF" + struct.pack("<IQQ", 3, 50_000_000, 0)
    assert any(
        f.rule_id == "MLA-GGUF-002" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(huge_tensors, "huge_t.gguf")
    )

    huge_kvs = b"GGUF" + struct.pack("<IQQ", 3, 0, 50_000_000)
    assert any(
        f.rule_id == "MLA-GGUF-003" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(huge_kvs, "huge_kv.gguf")
    )

    huge_arr = _make_gguf([_gstr("arr") + struct.pack("<IIQ", 9, 4, 10_000_000)])
    assert any(
        f.rule_id == "MLA-GGUF-003" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(huge_arr, "huge_arr.gguf")
    )


def test_unknown_kv_type_and_duplicate_keys() -> None:
    bad_type = _make_gguf([_gstr("k") + struct.pack("<I", 999)])
    assert any(
        f.rule_id == "MLA-GGUF-004" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(bad_type, "bad_type.gguf")
    )

    dup_keys = _make_gguf(
        [
            _kv_str("tokenizer.chat_template", "{{ message }}"),
            _kv_str("tokenizer.chat_template", "{{ message }}"),
        ]
    )
    assert any(
        f.rule_id == "MLA-GGUF-005" and f.severity is Severity.HIGH
        for f in scan_gguf_bytes(dup_keys, "dup.gguf")
    )


@pytest.mark.parametrize(
    "template",
    [
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{{ self.__init__.__globals__['__builtins__'] }}",
        "{{ cycler.__init__.__globals__.os.popen('id').read() }}",
        "{{ joiner.__init__.__globals__ }}",
        "{{ lipsum.__globals__['os'].popen('whoami').read() }}",
        "{{ namespace.__init__.__globals__ }}",
        "{{ namespace }}",
        "{{ ''|attr('\\x5f\\x5fclass\\x5f\\x5f') }}",
        "{{ subprocess.check_output(['id']) }}",
        "{{ eval('1+1') }}",
        "{{ exec('import os') }}",
        "{% import 'evil.j2' as e %}",
        "{{ __import__('os').system('id') }}",
    ],
)
def test_jinja2_ssti_gadgets_detected(template: str) -> None:
    payload = _make_gguf([_kv_str("tokenizer.chat_template", template)])
    findings = scan_gguf_bytes(payload, "ssti.gguf")
    assert any(f.rule_id == "MLA-GGUF-006" and f.severity is Severity.CRITICAL for f in findings)


def test_demo_ssti_gguf_fixture_caught() -> None:
    findings = scan_gguf_bytes(build_ssti_gguf_bytes(), "demo_ssti.gguf")
    assert any(f.rule_id == "MLA-GGUF-006" and f.severity is Severity.CRITICAL for f in findings)


def test_path_traversal_and_null_byte_in_metadata() -> None:
    payload = _make_gguf(
        [
            _kv_str("general.source_path", "../../../etc/passwd"),
            _kv_str("general.extra", "clean\x00hidden"),
        ]
    )
    findings = scan_gguf_bytes(payload, "traversal.gguf")
    assert sum(1 for f in findings if f.rule_id == "MLA-GGUF-007") >= 2


def test_truncated_kv_string_and_tensor_info_fail_closed() -> None:
    # Declares 1 KV string of length 500, but buffer ends after 5 bytes
    trunc_kv = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 500) + b"short"
    assert any(
        f.rule_id == "MLA-GGUF-008" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(trunc_kv, "trunc_kv.gguf")
    )

    # Declares 1 tensor, 0 KVs, but missing tensor info header
    trunc_tensor = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    assert any(
        f.rule_id == "MLA-GGUF-008" and f.severity is Severity.CRITICAL
        for f in scan_gguf_bytes(trunc_tensor, "trunc_tensor.gguf")
    )

    # Custom string length policy cap
    long_str = _make_gguf([_kv_str("k", "a" * 200)])
    capped = scan_gguf_bytes(long_str, "cap.gguf", policy=ScanPolicy(max_gguf_string_bytes=64))
    assert any(f.rule_id == "MLA-GGUF-003" for f in capped)
