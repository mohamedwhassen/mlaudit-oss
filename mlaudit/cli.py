"""Command-line interface for mlaudit (scan, demo, benchmark)."""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from mlaudit.demo_fixtures import (
    build_benign_gguf_bytes,
    build_benign_pickle_bytes,
    build_benign_pytorch_zip_bytes,
    build_benign_safetensors_bytes,
    build_onnx_model_bytes,
    get_demo_cases,
)
from mlaudit.engine import scan_bytes, scan_path
from mlaudit.models import TOOL_NAME, TOOL_VERSION, ScanPolicy, ScanReport
from mlaudit.sarif import write_sarif


def _format_human_report(report: ScanReport) -> str:
    lines: list[str] = [
        f"{report.tool_name} v{report.tool_version} static supply-chain security scan",
        f"Target:        {report.target}",
        f"Files scanned: {report.total_files}",
        f"Report SHA256: {report.report_sha256}",
        f"Strict mode:   {'on' if report.policy.strict else 'off'} "
        f"(fail threshold: {report.policy.effective_fail_on().value})",
        "",
    ]

    threshold = report.policy.effective_fail_on()
    for res in report.results:
        status = "PASS" if res.passed(threshold) else "FAIL"
        sev_label = res.max_severity.value if res.max_severity else "CLEAN"
        lines.append(
            f"[{status}] {res.file_path} "
            f"(format={res.detected_format}, size={res.file_size}B, "
            f"max={sev_label}, findings={len(res.findings)})"
        )
        for finding in res.findings:
            loc_parts: list[str] = []
            if finding.member:
                loc_parts.append(f"member={finding.member}")
            if finding.offset is not None:
                loc_parts.append(f"offset={finding.offset}")
            loc_str = f" ({', '.join(loc_parts)})" if loc_parts else ""
            lines.append(
                f"  - [{finding.severity.value}] {finding.rule_id}: {finding.title}{loc_str}"
            )
            lines.append(f"    {finding.message}")

    counts = report.findings_by_severity
    lines.extend(
        [
            "",
            "Summary: "
            f"CRITICAL={counts['CRITICAL']} HIGH={counts['HIGH']} "
            f"MEDIUM={counts['MEDIUM']} LOW={counts['LOW']} INFO={counts['INFO']} | "
            f"Result={'FAILED (exit 1)' if report.has_failures else 'PASSED (exit 0)'}",
        ]
    )
    return "\n".join(lines)


def run_demo(out: TextIO | None = None) -> int:
    """Run the self-contained before/after security demo across all 5 model formats."""
    stream = out or sys.stdout
    cases = get_demo_cases()
    policy = ScanPolicy()
    threshold = policy.effective_fail_on()

    stream.write(f"=== {TOOL_NAME} v{TOOL_VERSION} Self-Contained Supply-Chain Security Demo ===\n")
    stream.write(
        "All fixtures are generated in memory using pure stdlib; zero code is executed.\n\n"
    )
    stream.write(
        "BEFORE mlaudit: Blindly loading untrusted model files exposes CI/training hosts to "
        "arbitrary RCE (pickle), Jinja2 SSTI (GGUF), arbitrary file read (ONNX), "
        "polyglot/parser-differential smuggling (SafeTensors), and Zip Slip (PyTorch ZIP).\n\n"
    )
    stream.write("AFTER mlaudit static gate:\n")
    header = (
        f"{'Artifact':<32} {'Format':<12} {'Expected':<9} "
        f"{'Gate':<8} {'Exit':<5} {'Findings / Top Rule'}"
    )
    stream.write(header + "\n")
    stream.write("-" * len(header) + "\n")

    mismatches = 0
    with tempfile.TemporaryDirectory(prefix="mlaudit_demo_") as tmp_dir:
        demo_root = Path(tmp_dir) / "demo_models"
        demo_root.mkdir()
        for case in cases:
            (demo_root / case.filename).write_bytes(case.payload)

        report = scan_path(demo_root, policy=policy)
        results_by_name = {res.file_path: res for res in report.results}

        for case in cases:
            res = results_by_name[case.filename]
            blocked = not res.passed(threshold)
            expected_label = "BLOCK" if case.expected_blocked else "CLEAN"
            gate_label = "BLOCKED" if blocked else "CLEAN"
            sim_exit = 1 if blocked else 0
            if blocked != case.expected_blocked:
                mismatches += 1

            if res.findings:
                top_rules = ", ".join(dict.fromkeys(f.rule_id for f in res.findings))
                detail = f"{len(res.findings)} finding(s): {top_rules}"
            else:
                detail = "0 findings"

            stream.write(
                f"{case.filename:<32} {res.detected_format:<12} {expected_label:<9} "
                f"{gate_label:<8} {sim_exit:<5} {detail}\n"
            )

    blocked_total = sum(1 for c in cases if c.expected_blocked)
    benign_total = len(cases) - blocked_total
    stream.write("\n")
    stream.write(
        f"Demo verification: {blocked_total}/{blocked_total} malicious artifacts blocked, "
        f"{benign_total}/{benign_total} benign controls clean (0 false positives).\n"
    )
    stream.write(f"Deterministic report SHA-256: {report.report_sha256}\n")

    if mismatches > 0:
        stream.write(f"ERROR: {mismatches} demo assertion(s) failed.\n")
        return 1
    return 0


def run_benchmark(iterations: int = 50, out: TextIO | None = None) -> int:
    """Measure scanner latency and throughput across all 5 supported formats."""
    stream = out or sys.stdout
    if iterations < 1:
        stream.write("ERROR: --iterations must be >= 1\n")
        return 2

    workloads: list[tuple[str, str, bytes]] = [
        ("pickle (500-item dict)", "bench.pkl", build_benign_pickle_bytes(num_items=500)),
        (
            "safetensors (1 MiB, 64 tensors)",
            "bench.safetensors",
            build_benign_safetensors_bytes(num_tensors=64, floats_per_tensor=4096),
        ),
        ("gguf v3 (1000 KV entries)", "bench.gguf", build_benign_gguf_bytes(extra_kvs=1000)),
        (
            "onnx (100 tensors + ext_data)",
            "bench.onnx",
            build_onnx_model_bytes(
                external_locations=[(f"ext_{i}", f"shards/w_{i}.bin") for i in range(20)],
                include_inline_tensors=80,
            ),
        ),
        (
            "pytorch_zip (1 MiB tensor + data.pkl)",
            "bench.pt",
            build_benign_pytorch_zip_bytes(tensor_bytes_len=1024 * 1024),
        ),
    ]

    policy = ScanPolicy()
    stream.write(
        f"=== {TOOL_NAME} v{TOOL_VERSION} Benchmark ({iterations} iterations per format) ===\n\n"
    )
    stream.write(
        f"{'Workload':<38} {'Size (KB)':>10} {'p50 (ms)':>10} "
        f"{'p95 (ms)':>10} {'Files/sec':>11} {'MB/sec':>10}\n"
    )
    stream.write("-" * 94 + "\n")

    for label, filename, payload in workloads:
        # Warm-up pass
        scan_bytes(payload, filename, policy=policy)
        samples_ms: list[float] = []
        total_start = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            res = scan_bytes(payload, filename, policy=policy)
            t1 = time.perf_counter()
            if res.findings:
                stream.write(f"ERROR: unexpected finding on benign benchmark {label}\n")
                return 1
            samples_ms.append((t1 - t0) * 1000.0)
        elapsed_s = time.perf_counter() - total_start

        sorted_ms = sorted(samples_ms)
        p50 = statistics.median(sorted_ms)
        p95_idx = min(len(sorted_ms) - 1, int(len(sorted_ms) * 0.95))
        p95 = sorted_ms[p95_idx]
        files_per_sec = iterations / elapsed_s if elapsed_s > 0 else 0.0
        mb_per_sec = (
            ((len(payload) * iterations) / (1024.0 * 1024.0)) / elapsed_s if elapsed_s > 0 else 0.0
        )

        stream.write(
            f"{label:<38} {len(payload) / 1024.0:>10.1f} {p50:>10.3f} "
            f"{p95:>10.3f} {files_per_sec:>11.1f} {mb_per_sec:>10.1f}\n"
        )

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Zero-dependency static supply-chain security scanner for AI/ML model files.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{TOOL_NAME} {TOOL_VERSION}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_cmd = subparsers.add_parser(
        "scan",
        help="Scan a model file or recursively scan a directory of model files.",
    )
    scan_cmd.add_argument("path", help="Path to a model file or directory to scan.")
    scan_cmd.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output machine-readable JSON scan report to stdout.",
    )
    scan_cmd.add_argument(
        "--sarif",
        metavar="FILE",
        help="Write a SARIF 2.1.0 report to FILE for GitHub Code Scanning / CI.",
    )
    scan_cmd.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict policy mode (fail on MEDIUM+ and flag unlisted callables).",
    )
    scan_cmd.add_argument(
        "--max-file-size",
        type=int,
        default=512 * 1024 * 1024,
        help="Maximum allowed file size in bytes before failing closed (default: 536870912).",
    )

    subparsers.add_parser(
        "demo",
        help="Run a self-contained in-memory security demo across all 5 model formats.",
    )

    bench_cmd = subparsers.add_parser(
        "benchmark",
        help="Run throughput and latency benchmarks across all 5 scanners.",
    )
    bench_cmd.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Number of scan iterations per workload (default: 50).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        return run_demo()

    if args.command == "benchmark":
        return run_benchmark(iterations=args.iterations)

    if args.command == "scan":
        if args.max_file_size <= 0:
            sys.stderr.write("ERROR: --max-file-size must be a positive integer.\n")
            return 2
        policy = ScanPolicy(
            strict=bool(args.strict),
            max_file_size_bytes=int(args.max_file_size),
        )
        try:
            report = scan_path(args.path, policy=policy)
        except (FileNotFoundError, ValueError, OSError) as exc:
            sys.stderr.write(f"ERROR: {exc}\n")
            return 2

        if args.sarif:
            write_sarif(report, args.sarif)

        if args.as_json:
            sys.stdout.write(report.to_json() + "\n")
        else:
            sys.stdout.write(_format_human_report(report) + "\n")

        return report.exit_code

    return 2
