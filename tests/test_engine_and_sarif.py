"""Integration tests for mlaudit.engine dispatcher and mlaudit.sarif exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlaudit.demo_fixtures import (
    build_benign_gguf_bytes,
    build_benign_safetensors_bytes,
    build_onnx_model_bytes,
    build_poisoned_pickle_bytes,
    build_ssti_gguf_bytes,
)
from mlaudit.engine import scan_bytes, scan_file, scan_path
from mlaudit.models import ScanPolicy, Severity
from mlaudit.sarif import SARIF_SCHEMA, SARIF_VERSION, report_to_sarif, write_sarif


def test_magic_bytes_override_disguised_safetensors_extension() -> None:
    # A malicious pickle renamed to .safetensors must trigger mismatch AND pickle detection
    res = scan_bytes(build_poisoned_pickle_bytes(), "disguised.safetensors")
    assert res.detected_format == "pickle"
    rule_ids = {f.rule_id for f in res.findings}
    assert "MLA-ENG-002" in rule_ids
    assert "MLA-PKL-001" in rule_ids


def test_pre_stat_max_file_size_blocks_without_reading(tmp_path: Path) -> None:
    large = tmp_path / "oversized.safetensors"
    large.write_bytes(b"\x00" * 2048)

    res = scan_file(large, policy=ScanPolicy(max_file_size_bytes=512))
    assert res.detected_format == "oversized"
    assert res.sha256 == "SKIPPED_MAX_FILE_SIZE"
    assert any(f.rule_id == "MLA-ENG-001" and f.severity is Severity.HIGH for f in res.findings)


def test_recursive_directory_scan_deterministic_and_sorted(tmp_path: Path) -> None:
    sub_a = tmp_path / "a_models"
    sub_b = tmp_path / "b_models"
    sub_a.mkdir()
    sub_b.mkdir()

    (sub_b / "clean.gguf").write_bytes(build_benign_gguf_bytes())
    (sub_a / "clean.safetensors").write_bytes(build_benign_safetensors_bytes())
    (sub_a / "evil.onnx").write_bytes(build_onnx_model_bytes([("w", "../../etc/passwd")]))
    (tmp_path / "notes.txt").write_text("non-model file ignored during dir walk", encoding="utf-8")

    rep1 = scan_path(tmp_path)
    rep2 = scan_path(tmp_path)

    paths = [r.file_path for r in rep1.results]
    assert paths == ["a_models/clean.safetensors", "a_models/evil.onnx", "b_models/clean.gguf"]
    assert rep1.report_sha256 == rep2.report_sha256
    assert rep1.total_files == 3
    assert rep1.has_failures is True
    assert rep1.exit_code == 1


def test_legacy_raw_pickle_pt_extension_dispatches_without_false_mismatch() -> None:
    res = scan_bytes(build_poisoned_pickle_bytes(), "legacy_weights.pt")
    assert res.detected_format == "pickle"
    rule_ids = {f.rule_id for f in res.findings}
    assert "MLA-ENG-002" not in rule_ids
    assert "MLA-PKL-001" in rule_ids


def test_unknown_single_file_flagged_according_to_strictness() -> None:
    res_default = scan_bytes(b"random opaque bytes", "mystery.xyz")
    assert res_default.detected_format == "unknown"
    assert res_default.findings[0].rule_id == "MLA-ENG-003"
    assert res_default.findings[0].severity is Severity.LOW
    assert res_default.passed(Severity.HIGH)

    res_strict = scan_bytes(b"random opaque bytes", "mystery.xyz", policy=ScanPolicy(strict=True))
    assert res_strict.findings[0].severity is Severity.MEDIUM
    assert not res_strict.passed(Severity.MEDIUM)


def test_nonexistent_target_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_path(tmp_path / "does_not_exist.onnx")


def test_sarif_2_1_0_schema_validity_and_file_export(tmp_path: Path) -> None:
    (tmp_path / "evil.gguf").write_bytes(build_ssti_gguf_bytes())
    (tmp_path / "evil.pkl").write_bytes(build_poisoned_pickle_bytes())
    report = scan_path(tmp_path)

    sarif = report_to_sarif(report)
    assert sarif["$schema"] == SARIF_SCHEMA
    assert sarif["version"] == SARIF_VERSION
    assert len(sarif["runs"]) == 1

    run = sarif["runs"][0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "mlaudit"
    assert driver["version"] == "0.1.0"
    assert driver["informationUri"] == "https://github.com/mohamedwhassen/mlaudit-oss"

    rule_ids = {r["id"] for r in driver["rules"]}
    assert {"MLA-GGUF-006", "MLA-PKL-001"}.issubset(rule_ids)
    assert len(run["results"]) == report.total_findings
    for item in run["results"]:
        assert item["ruleId"] in rule_ids
        assert item["level"] in ("error", "warning", "note")
        assert item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert len(item["partialFingerprints"]["primaryLocationHash"]) == 64

    out_path = tmp_path / "out" / "mlaudit.sarif"
    written = write_sarif(report, out_path)
    assert written == out_path
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["version"] == "2.1.0"
    assert loaded["runs"][0]["properties"]["reportSha256"] == report.report_sha256
