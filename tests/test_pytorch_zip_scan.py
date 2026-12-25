"""Security and archive integrity tests for mlaudit.scanners.pytorch_zip_scan."""

from __future__ import annotations

import io
import warnings
import zipfile

from mlaudit.demo_fixtures import (
    build_benign_pytorch_zip_bytes,
    build_poisoned_pytorch_data_pkl,
    build_poisoned_pytorch_zip_bytes,
)
from mlaudit.models import ScanPolicy, Severity
from mlaudit.scanners.pytorch_zip_scan import scan_pytorch_zip_bytes


def _make_zip(
    entries: list[tuple[str, bytes | str]],
    compress: int = zipfile.ZIP_DEFLATED,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=compress) as zf:
        for name, content in entries:
            zf.writestr(name, content)
    return buf.getvalue()


def test_benign_pytorch_zip_zero_findings() -> None:
    payload = build_benign_pytorch_zip_bytes()
    assert scan_pytorch_zip_bytes(payload, "clean.pt") == []


def test_zip_slip_relative_absolute_and_windows_paths_caught() -> None:
    payload = _make_zip(
        [
            ("../../.ssh/authorized_keys", "ssh-ed25519 AAAA"),
            ("/etc/cron.d/pwn", "* * * * * root id"),
            (r"C:\Users\Public\run.bat", "echo pwn"),
        ]
    )
    findings = scan_pytorch_zip_bytes(payload, "zipslip.pt")
    slip_findings = [f for f in findings if f.rule_id == "MLA-ZIP-004"]
    assert len(slip_findings) == 3
    assert all(f.severity is Severity.CRITICAL for f in slip_findings)


def test_zip_bomb_compression_ratio_caught_without_full_expansion() -> None:
    # 512 KiB of zeros compresses down to ~500 bytes (> 1000x ratio)
    bomb_zip = _make_zip([("archive/data/0", b"\x00" * (512 * 1024))])
    findings = scan_pytorch_zip_bytes(bomb_zip, "bomb_ratio.pt")
    assert any(f.rule_id == "MLA-ZIP-006" and f.severity is Severity.CRITICAL for f in findings)


def test_zip_bomb_uncompressed_total_cap_caught() -> None:
    payload = _make_zip([("archive/data/0", b"A" * 4096)], compress=zipfile.ZIP_STORED)
    policy = ScanPolicy(max_zip_uncompressed_bytes=1024)
    findings = scan_pytorch_zip_bytes(payload, "bomb_size.pt", policy=policy)
    assert any(f.rule_id == "MLA-ZIP-006" and f.severity is Severity.CRITICAL for f in findings)


def test_zip_entry_count_cap_caught() -> None:
    payload = _make_zip([(f"archive/data/{i}", b"x") for i in range(12)])
    policy = ScanPolicy(max_zip_entries=5)
    findings = scan_pytorch_zip_bytes(payload, "many_entries.pt", policy=policy)
    assert any(f.rule_id == "MLA-ZIP-002" and f.severity is Severity.CRITICAL for f in findings)


def test_duplicate_zip_member_names_flagged() -> None:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("archive/data.pkl", b"\x80\x04}.")
            zf.writestr("archive/data.pkl", build_poisoned_pytorch_data_pkl())
    findings = scan_pytorch_zip_bytes(buf.getvalue(), "dup_member.pt")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-ZIP-003" in rule_ids
    assert "MLA-PKL-001" in rule_ids


def test_embedded_poisoned_pickle_forwarded_with_member_attribution() -> None:
    payload = _make_zip([("archive/data.pkl", build_poisoned_pytorch_data_pkl())])
    findings = scan_pytorch_zip_bytes(payload, "poisoned.pt")
    pkl_findings = [f for f in findings if f.rule_id == "MLA-PKL-001"]
    assert len(pkl_findings) == 1
    assert pkl_findings[0].member == "archive/data.pkl"
    assert pkl_findings[0].severity is Severity.CRITICAL


def test_trailing_polyglot_bytes_and_inner_archive_both_detected() -> None:
    findings = scan_pytorch_zip_bytes(build_poisoned_pytorch_zip_bytes(), "polyglot.pt")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-ZIP-007" in rule_ids
    assert "MLA-ZIP-004" in rule_ids
    assert "MLA-PKL-001" in rule_ids


def test_prepended_polyglot_symlink_and_executable_member_detected() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        sym_info = zipfile.ZipInfo("archive/link")
        sym_info.external_attr = (0o120777 << 16)
        zf.writestr(sym_info, "/etc/passwd")
        zf.writestr("archive/payload.sh", "#!/bin/sh\nid\n")
    prepended = b"#!/bin/sh\n# polyglot header\n" + buf.getvalue()

    findings = scan_pytorch_zip_bytes(prepended, "sfx_poly.pt")
    rule_ids = {f.rule_id for f in findings}
    assert "MLA-ZIP-009" in rule_ids
    assert "MLA-ZIP-005" in rule_ids
    assert "MLA-ZIP-008" in rule_ids


def test_corrupted_and_truncated_zip_fail_closed() -> None:
    assert any(
        f.rule_id == "MLA-ZIP-001" and f.severity is Severity.CRITICAL
        for f in scan_pytorch_zip_bytes(b"PK\x03\x04short", "trunc.pt")
    )
    assert any(
        f.rule_id == "MLA-ZIP-001" and f.severity is Severity.CRITICAL
        for f in scan_pytorch_zip_bytes(b"PK\x03\x04" + b"\xff" * 64, "corrupt.pt")
    )
