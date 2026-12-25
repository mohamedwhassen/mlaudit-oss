"""Unit tests for mlaudit.models data structures, policies, and report hashing."""

from __future__ import annotations

import json

from mlaudit.models import (
    FileScanResult,
    Finding,
    ScanPolicy,
    ScanReport,
    Severity,
)


def test_severity_ordering_and_sarif_levels() -> None:
    assert Severity.INFO.rank < Severity.LOW.rank < Severity.MEDIUM.rank
    assert Severity.MEDIUM.rank < Severity.HIGH.rank < Severity.CRITICAL.rank
    assert Severity.CRITICAL.meets_threshold(Severity.HIGH)
    assert not Severity.MEDIUM.meets_threshold(Severity.HIGH)
    assert Severity.CRITICAL.sarif_level == "error"
    assert Severity.HIGH.sarif_level == "error"
    assert Severity.MEDIUM.sarif_level == "warning"
    assert Severity.LOW.sarif_level == "note"
    assert Severity.INFO.sarif_level == "note"


def test_finding_serialization_omits_unset_optionals() -> None:
    minimal = Finding(
        rule_id="MLA-TEST-001",
        severity=Severity.HIGH,
        scanner="pickle",
        title="Test title",
        message="Test message",
        file_path="model.pkl",
    )
    payload = minimal.to_dict()
    assert payload["rule_id"] == "MLA-TEST-001"
    assert payload["severity"] == "HIGH"
    assert "offset" not in payload
    assert "member" not in payload
    assert "evidence" not in payload


def test_scan_policy_strict_lowers_fail_threshold() -> None:
    default_policy = ScanPolicy()
    strict_policy = ScanPolicy(strict=True)
    assert default_policy.effective_fail_on() is Severity.HIGH
    assert strict_policy.effective_fail_on() is Severity.MEDIUM


def test_report_sha256_is_deterministic_across_timings() -> None:
    finding = Finding(
        rule_id="MLA-PKL-001",
        severity=Severity.CRITICAL,
        scanner="pickle",
        title="Unsafe callable",
        message="os.system detected",
        file_path="a.pkl",
        offset=4,
    )
    res_fast = FileScanResult(
        file_path="a.pkl",
        file_size=42,
        sha256="abc123",
        detected_format="pickle",
        scanners_run=("pickle",),
        findings=(finding,),
        duration_ms=0.25,
    )
    res_slow = FileScanResult(
        file_path="a.pkl",
        file_size=42,
        sha256="abc123",
        detected_format="pickle",
        scanners_run=("pickle",),
        findings=(finding,),
        duration_ms=99.81,
    )
    policy = ScanPolicy()
    rep1 = ScanReport.create("a.pkl", (res_fast,), policy)
    rep2 = ScanReport.create("a.pkl", (res_slow,), policy)
    assert rep1.report_sha256 == rep2.report_sha256
    assert rep1.exit_code == 1
    assert rep1.findings_by_severity["CRITICAL"] == 1
    parsed = json.loads(rep1.to_json())
    assert parsed["summary"]["passed"] is False
    assert parsed["report_sha256"] == rep1.report_sha256


def test_clean_report_passes_with_exit_code_zero() -> None:
    res = FileScanResult(
        file_path="clean.safetensors",
        file_size=128,
        sha256="def456",
        detected_format="safetensors",
        scanners_run=("safetensors",),
        findings=(),
        duration_ms=0.1,
    )
    report = ScanReport.create("clean.safetensors", (res,), ScanPolicy())
    assert res.max_severity is None
    assert res.passed()
    assert not report.has_failures
    assert report.exit_code == 0
