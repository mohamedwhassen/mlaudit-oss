"""End-to-end CLI tests for `mlaudit scan`, `mlaudit demo`, and `mlaudit benchmark`."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from mlaudit.cli import main, run_benchmark, run_demo
from mlaudit.demo_fixtures import (
    build_benign_safetensors_bytes,
    build_poisoned_pickle_bytes,
)


def test_cli_demo_passes_and_produces_reproducible_hash() -> None:
    buf1 = io.StringIO()
    buf2 = io.StringIO()
    rc1 = run_demo(out=buf1)
    rc2 = run_demo(out=buf2)
    assert rc1 == 0
    assert rc2 == 0
    assert buf1.getvalue() == buf2.getvalue()
    assert "6/6 malicious artifacts blocked, 5/5 benign controls clean" in buf1.getvalue()


def test_cli_scan_clean_and_malicious_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_file = tmp_path / "clean.safetensors"
    clean_file.write_bytes(build_benign_safetensors_bytes())
    assert main(["scan", str(clean_file)]) == 0
    captured = capsys.readouterr()
    assert "PASSED (exit 0)" in captured.out

    bad_file = tmp_path / "bad.pkl"
    bad_file.write_bytes(build_poisoned_pickle_bytes())
    assert main(["scan", str(bad_file)]) == 1
    captured_bad = capsys.readouterr()
    assert "FAILED (exit 1)" in captured_bad.out
    assert "MLA-PKL-001" in captured_bad.out


def test_cli_scan_json_and_sarif_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "bad.pkl"
    bad_file.write_bytes(build_poisoned_pickle_bytes())
    sarif_file = tmp_path / "results.sarif"

    rc = main(["scan", str(bad_file), "--json", "--sarif", str(sarif_file)])
    assert rc == 1

    captured = capsys.readouterr()
    report_json = json.loads(captured.out)
    assert report_json["tool_name"] == "mlaudit"
    assert report_json["summary"]["exit_code"] == 1
    assert report_json["summary"]["total_findings"] >= 1

    sarif_doc = json.loads(sarif_file.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    assert sarif_doc["runs"][0]["results"][0]["ruleId"] == "MLA-PKL-001"


def test_cli_scan_strict_mode_fails_on_unlisted_callable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    custom_pkl = tmp_path / "custom.pkl"
    custom_pkl.write_bytes(b"\x80\x04\x8c\x0acustom_pkg\x8c\x05Layer\x93)R.")

    assert main(["scan", str(custom_pkl)]) == 0
    capsys.readouterr()
    assert main(["scan", str(custom_pkl), "--strict"]) == 1
    capsys.readouterr()


def test_cli_scan_missing_path_and_invalid_max_size_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["scan", str(tmp_path / "missing.onnx")]) == 2
    assert "ERROR:" in capsys.readouterr().err

    assert main(["scan", str(tmp_path), "--max-file-size", "0"]) == 2
    assert "ERROR:" in capsys.readouterr().err


def test_cli_benchmark_executes_cleanly() -> None:
    buf = io.StringIO()
    rc = run_benchmark(iterations=3, out=buf)
    assert rc == 0
    output = buf.getvalue()
    assert "safetensors (1 MiB, 64 tensors)" in output
    assert "pytorch_zip (1 MiB tensor + data.pkl)" in output
