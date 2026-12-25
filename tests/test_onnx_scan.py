"""Security and protobuf wire-format tests for mlaudit.scanners.onnx_scan."""

from __future__ import annotations

import pytest

from mlaudit.demo_fixtures import (
    build_onnx_model_bytes,
    encode_pb_len_field,
    encode_pb_string_entry,
    encode_pb_varint_field,
    encode_varint,
)
from mlaudit.models import ScanPolicy, Severity
from mlaudit.scanners.onnx_scan import scan_onnx_bytes


def test_benign_onnx_with_relative_external_data_zero_findings() -> None:
    payload = build_onnx_model_bytes(
        external_locations=[
            ("layer0.weight", "weights.bin"),
            ("layer1.weight", "shards/layer_1.data"),
        ],
        include_inline_tensors=3,
    )
    assert scan_onnx_bytes(payload, "clean.onnx") == []


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret.bin",
        "../../../etc/passwd",
        "shards/../../etc/shadow",
        r"..\..\Windows\win.ini",
        "%2e%2e/keys.pem",
    ],
)
def test_external_data_directory_traversal_caught(bad_path: str) -> None:
    payload = build_onnx_model_bytes([("w", bad_path)])
    findings = scan_onnx_bytes(payload, "traversal.onnx")
    assert any(f.rule_id == "MLA-ONNX-002" and f.severity is Severity.CRITICAL for f in findings)


@pytest.mark.parametrize(
    "abs_path",
    [
        "/etc/passwd",
        "/var/run/secrets/token",
        r"C:\Windows\System32\config\SAM",
        "D:/private/key.pem",
        r"\Windows\win.ini",
    ],
)
def test_external_data_absolute_paths_caught(abs_path: str) -> None:
    payload = build_onnx_model_bytes([("w", abs_path)])
    findings = scan_onnx_bytes(payload, "abs.onnx")
    assert any(f.rule_id == "MLA-ONNX-003" and f.severity is Severity.CRITICAL for f in findings)


@pytest.mark.parametrize(
    "unc_or_uri",
    [
        r"\\attacker-host\share\weights.bin",
        "//attacker-host/share/weights.bin",
        "file:///etc/passwd",
        "http://evil.example/payload.bin",
        "smb://10.0.0.1/share/model",
    ],
)
def test_external_data_unc_and_uri_schemes_caught(unc_or_uri: str) -> None:
    payload = build_onnx_model_bytes([("w", unc_or_uri)])
    findings = scan_onnx_bytes(payload, "unc.onnx")
    assert any(f.rule_id == "MLA-ONNX-004" and f.severity is Severity.CRITICAL for f in findings)


def test_external_data_null_byte_injection_caught() -> None:
    payload = build_onnx_model_bytes([("w", "weights.bin\x00/etc/passwd")])
    findings = scan_onnx_bytes(payload, "nul.onnx")
    assert any(f.rule_id == "MLA-ONNX-001" and f.severity is Severity.CRITICAL for f in findings)


def test_traversal_hidden_inside_nested_subgraph_node_attribute_caught() -> None:
    # Build TensorProto inside AttributeProto(t=field 5) inside NodeProto inside nested GraphProto
    ext_entry = encode_pb_string_entry("location", "../../etc/hosts")
    tensor = (
        encode_pb_len_field(8, b"hidden_const")
        + encode_pb_len_field(13, ext_entry)
        + encode_pb_varint_field(14, 1)
    )
    inner_attr = encode_pb_len_field(5, tensor)  # AttributeProto.t
    inner_node = encode_pb_len_field(5, inner_attr)  # NodeProto.attribute
    inner_graph = encode_pb_len_field(1, inner_node)  # GraphProto.node
    outer_attr = encode_pb_len_field(6, inner_graph)  # AttributeProto.g (subgraph)
    outer_node = encode_pb_len_field(5, outer_attr)
    outer_graph = encode_pb_len_field(1, outer_node)
    model = encode_pb_varint_field(1, 9) + encode_pb_len_field(7, outer_graph)

    findings = scan_onnx_bytes(model, "nested_subgraph.onnx")
    assert any(f.rule_id == "MLA-ONNX-002" and f.severity is Severity.CRITICAL for f in findings)


def test_overlong_varint_bomb_fails_closed() -> None:
    # 12 bytes with continuation bit 0x80 set
    bomb = b"\x80" * 12 + b"\x01"
    findings = scan_onnx_bytes(bomb, "varint_bomb.onnx")
    assert any(f.rule_id == "MLA-ONNX-005" and f.severity is Severity.CRITICAL for f in findings)


def test_truncated_length_delimited_and_invalid_wire_type_fail_closed() -> None:
    # Field 7 wire type 2 claiming 999999 bytes with only 3 bytes following
    oob = encode_varint((7 << 3) | 2) + encode_varint(999_999) + b"abc"
    f_oob = scan_onnx_bytes(oob, "oob.onnx")
    assert any(f.rule_id == "MLA-ONNX-006" and f.severity is Severity.CRITICAL for f in f_oob)

    # Wire type 3 (deprecated start group) rejected fail-closed
    bad_wire = encode_varint((1 << 3) | 3)
    f_wire = scan_onnx_bytes(bad_wire, "bad_wire.onnx")
    assert any(f.rule_id == "MLA-ONNX-005" and f.severity is Severity.CRITICAL for f in f_wire)


def test_deeply_nested_wire_bomb_fails_closed() -> None:
    # Nest GraphProto -> NodeProto -> AttributeProto.g -> GraphProto exceeding max_onnx_depth
    blob = encode_pb_len_field(2, b"leaf")
    for _ in range(12):
        node = encode_pb_len_field(5, encode_pb_len_field(6, blob))
        blob = encode_pb_len_field(1, node)
    model = encode_pb_len_field(7, blob)

    findings = scan_onnx_bytes(model, "deep.onnx", policy=ScanPolicy(max_onnx_depth=8))
    assert any(f.rule_id == "MLA-ONNX-007" and f.severity is Severity.CRITICAL for f in findings)


def test_empty_file_and_missing_external_location_fail_closed() -> None:
    assert any(f.rule_id == "MLA-ONNX-005" for f in scan_onnx_bytes(b"", "empty.onnx"))

    # Tensor declares data_location=1 (EXTERNAL) with no 'location' key
    tensor = encode_pb_len_field(8, b"orphan") + encode_pb_varint_field(14, 1)
    model = encode_pb_len_field(7, encode_pb_len_field(5, tensor))
    findings = scan_onnx_bytes(model, "orphan_ext.onnx")
    assert any(f.rule_id == "MLA-ONNX-008" and f.severity is Severity.HIGH for f in findings)
