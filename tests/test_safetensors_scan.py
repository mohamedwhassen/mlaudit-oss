"""Security and integrity tests for mlaudit.scanners.safetensors_scan."""

from __future__ import annotations

import json
import struct

from mlaudit.demo_fixtures import build_benign_safetensors_bytes, build_malicious_safetensors_bytes
from mlaudit.models import ScanPolicy, Severity
from mlaudit.scanners.safetensors_scan import scan_safetensors_bytes


def _pack_st(header_bytes: bytes, body: bytes) -> bytes:
    return struct.pack("<Q", len(header_bytes)) + header_bytes + body


def test_benign_safetensors_zero_findings() -> None:
    payload = build_benign_safetensors_bytes(num_tensors=3, floats_per_tensor=8)
    assert scan_safetensors_bytes(payload, "clean.safetensors") == []


def test_truncated_below_8_bytes_fails_closed() -> None:
    findings = scan_safetensors_bytes(b"\x01\x02\x03", "short.safetensors")
    assert any(f.rule_id == "MLA-SFT-001" and f.severity is Severity.CRITICAL for f in findings)


def test_header_length_zero_and_uint64_overflow_cap() -> None:
    f_zero = scan_safetensors_bytes(struct.pack("<Q", 0) + b"{}", "zero.safetensors")
    assert any(f.rule_id == "MLA-SFT-002" and f.severity is Severity.CRITICAL for f in f_zero)

    f_huge = scan_safetensors_bytes(
        struct.pack("<Q", 0xFFFFFFFFFFFFFFFF) + b"{}", "overflow.safetensors"
    )
    assert any(f.rule_id == "MLA-SFT-002" and f.severity is Severity.CRITICAL for f in f_huge)


def test_header_length_exceeds_file_size() -> None:
    payload = struct.pack("<Q", 1024) + b'{"a":1}'
    findings = scan_safetensors_bytes(payload, "trunc_hdr.safetensors")
    assert any(f.rule_id == "MLA-SFT-003" and f.severity is Severity.CRITICAL for f in findings)


def test_malformed_json_invalid_utf8_and_nan_rejected() -> None:
    f_utf8 = scan_safetensors_bytes(_pack_st(b"\xff\xfe\xfd", b""), "bad_utf8.safetensors")
    assert any(f.rule_id == "MLA-SFT-004" for f in f_utf8)

    f_json = scan_safetensors_bytes(_pack_st(b"{not valid json", b""), "bad_json.safetensors")
    assert any(f.rule_id == "MLA-SFT-004" for f in f_json)

    f_nan = scan_safetensors_bytes(_pack_st(b'{"__metadata__": NaN}', b""), "nan.safetensors")
    assert any(f.rule_id == "MLA-SFT-004" for f in f_nan)


def test_duplicate_json_keys_root_and_nested_rejected() -> None:
    raw_root = (
        b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    f_root = scan_safetensors_bytes(_pack_st(raw_root, b"\x00" * 4), "dup_root.safetensors")
    assert any(f.rule_id == "MLA-SFT-005" and f.severity is Severity.CRITICAL for f in f_root)

    raw_meta = (
        b'{"__metadata__":{"a":"1","a":"2"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    f_meta = scan_safetensors_bytes(_pack_st(raw_meta, b"\x00" * 4), "dup_meta.safetensors")
    assert any(f.rule_id == "MLA-SFT-005" and f.severity is Severity.CRITICAL for f in f_meta)


def test_metadata_strict_string_type_and_suspicious_payload_checks() -> None:
    bad_type = json.dumps({"__metadata__": {"nested": 123}}).encode()
    f_type = scan_safetensors_bytes(_pack_st(bad_type, b""), "bad_meta.safetensors")
    assert any(f.rule_id == "MLA-SFT-006" and f.severity is Severity.HIGH for f in f_type)

    ssti_meta = json.dumps(
        {"__metadata__": {"template": "{{ ''.__class__.__subclasses__() }}"}}
    ).encode()
    f_ssti = scan_safetensors_bytes(_pack_st(ssti_meta, b""), "ssti_meta.safetensors")
    assert any(f.rule_id == "MLA-SFT-007" and f.severity is Severity.HIGH for f in f_ssti)


def test_inverted_out_of_bounds_and_size_mismatch_offsets() -> None:
    inv = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}).encode()
    assert any(
        f.rule_id == "MLA-SFT-008"
        for f in scan_safetensors_bytes(_pack_st(inv, b"\x00" * 8), "inv.safetensors")
    )

    oob = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
    assert any(
        f.rule_id == "MLA-SFT-009"
        for f in scan_safetensors_bytes(_pack_st(oob, b"\x00" * 8), "oob.safetensors")
    )

    mismatch = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}).encode()
    assert any(
        f.rule_id == "MLA-SFT-010"
        for f in scan_safetensors_bytes(_pack_st(mismatch, b"\x00" * 8), "mis.safetensors")
    )


def test_overlapping_offsets_and_unreferenced_gaps() -> None:
    overlap = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
        }
    ).encode()
    f_ov = scan_safetensors_bytes(_pack_st(overlap, b"\x00" * 24), "overlap.safetensors")
    assert any(f.rule_id == "MLA-SFT-011" and f.severity is Severity.CRITICAL for f in f_ov)

    gap = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
        }
    ).encode()
    f_gap = scan_safetensors_bytes(_pack_st(gap, b"\x00" * 24), "gap.safetensors")
    assert any(f.rule_id == "MLA-SFT-012" and f.severity is Severity.HIGH for f in f_gap)


def test_trailing_polyglot_bytes_and_combined_fixture() -> None:
    base = build_benign_safetensors_bytes(num_tensors=1, floats_per_tensor=4)
    f_plain = scan_safetensors_bytes(base + b"extra_padding_bytes", "trail.safetensors")
    assert any(f.rule_id == "MLA-SFT-013" and f.severity is Severity.HIGH for f in f_plain)

    f_zip = scan_safetensors_bytes(base + b"PK\x03\x04fakezip", "poly_zip.safetensors")
    assert any(f.rule_id == "MLA-SFT-013" and f.severity is Severity.CRITICAL for f in f_zip)

    f_combo = scan_safetensors_bytes(build_malicious_safetensors_bytes(), "combo.safetensors")
    rules = {f.rule_id for f in f_combo}
    assert {"MLA-SFT-005", "MLA-SFT-011", "MLA-SFT-013"}.issubset(rules)


def test_strict_non_monotonic_declaration_order() -> None:
    hdr = json.dumps(
        {
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        }
    ).encode()
    payload = _pack_st(hdr, b"\x00" * 16)
    assert scan_safetensors_bytes(payload, "reordered.safetensors") == []
    strict_f = scan_safetensors_bytes(
        payload, "reordered.safetensors", policy=ScanPolicy(strict=True)
    )
    assert any(f.rule_id == "MLA-SFT-014" and f.severity is Severity.MEDIUM for f in strict_f)
