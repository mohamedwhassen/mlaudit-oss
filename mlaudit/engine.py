"""Dispatch engine with pre-stat size caps, magic-byte sniffing, and SHA-256 provenance."""

from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path

from mlaudit.models import (
    FileScanResult,
    Finding,
    ScanPolicy,
    ScanReport,
    Severity,
)
from mlaudit.scanners.gguf_scan import scan_gguf_bytes
from mlaudit.scanners.onnx_scan import scan_onnx_bytes
from mlaudit.scanners.pickle_scan import scan_pickle_bytes
from mlaudit.scanners.pytorch_zip_scan import scan_pytorch_zip_bytes
from mlaudit.scanners.safetensors_scan import scan_safetensors_bytes

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".bin",
        ".ckpt",
        ".dill",
        ".gguf",
        ".joblib",
        ".onnx",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".safetensors",
    }
)

_EXT_TO_EXPECTED: dict[str, str] = {
    ".pkl": "pickle",
    ".pickle": "pickle",
    ".dill": "pickle",
    ".joblib": "pickle",
    ".safetensors": "safetensors",
    ".gguf": "gguf",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
    ".ckpt": "pytorch",
}


def _looks_like_safetensors(header: bytes, max_header_size: int) -> bool:
    if len(header) < 10:
        return False
    header_len: int = struct.unpack("<Q", header[:8])[0]
    if header_len < 2 or header_len > max_header_size:
        return False
    preview = header[8 : min(len(header), 64)].lstrip(b" \t\r\n")
    return preview.startswith(b"{")


def detect_format(
    file_path: str,
    header: bytes,
    policy: ScanPolicy,
) -> tuple[str, str | None, bool]:
    """Identify artifact format using magic bytes first, then extension fallback.

    Returns (detected_format, expected_format_from_ext, is_mismatch).
    """
    ext = Path(file_path).suffix.lower()
    expected = _EXT_TO_EXPECTED.get(ext)

    magic_format: str | None = None
    if header.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        magic_format = "pytorch_zip"
    elif header.startswith(b"GGUF"):
        magic_format = "gguf"
    elif len(header) >= 2 and header[0] == 0x80 and header[1] in (2, 3, 4, 5):
        magic_format = "pickle"
    elif _looks_like_safetensors(header, policy.max_header_size_bytes) and expected != "onnx":
        magic_format = "safetensors"

    if magic_format is not None:
        mismatch = False
        if expected == "pytorch":
            mismatch = magic_format not in ("pytorch_zip", "pickle")
        elif expected is not None:
            mismatch = magic_format != expected
        return magic_format, expected, mismatch

    # Extension fallback for formats without fixed leading magic bytes (ONNX, ASCII pickle,
    # or intentionally truncated/corrupt files whose scanner must fail closed).
    if expected == "pytorch":
        if b"PK\x03\x04" in header or b"PK\x05\x06" in header:
            return "pytorch_zip", expected, False
        return "pickle", expected, False
    if expected is not None:
        return expected, expected, False

    return "unknown", None, False


def _dispatch_bytes(
    data: bytes,
    detected_format: str,
    file_path: str,
    policy: ScanPolicy,
) -> tuple[tuple[str, ...], list[Finding]]:
    if detected_format == "pickle":
        return ("pickle",), scan_pickle_bytes(data, file_path, policy=policy)
    if detected_format == "safetensors":
        return ("safetensors",), scan_safetensors_bytes(data, file_path, policy=policy)
    if detected_format == "gguf":
        return ("gguf",), scan_gguf_bytes(data, file_path, policy=policy)
    if detected_format == "onnx":
        return ("onnx",), scan_onnx_bytes(data, file_path, policy=policy)
    if detected_format == "pytorch_zip":
        return ("pytorch_zip", "pickle"), scan_pytorch_zip_bytes(data, file_path, policy=policy)

    severity = Severity.MEDIUM if policy.strict else Severity.LOW
    return (
        ("engine",),
        [
            Finding(
                rule_id="MLA-ENG-003",
                severity=severity,
                scanner="engine",
                title="Unrecognized model file format",
                message=(
                    f"Could not determine a supported AI/ML serialization format for '{file_path}'."
                ),
                file_path=file_path,
                offset=0,
                cwe="CWE-434",
            )
        ],
    )


def scan_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
    format_hint: str | None = None,
) -> FileScanResult:
    """Scan an in-memory artifact payload and return a FileScanResult with SHA-256."""
    start_ns = time.perf_counter_ns()
    active_policy = policy or ScanPolicy()
    size = len(data)
    sha256_hex = hashlib.sha256(data).hexdigest()

    if size > active_policy.max_file_size_bytes:
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        finding = Finding(
            rule_id="MLA-ENG-001",
            severity=Severity.HIGH,
            scanner="engine",
            title="Artifact exceeds maximum policy file size cap",
            message=(
                f"Payload size {size} bytes exceeds max_file_size_bytes "
                f"({active_policy.max_file_size_bytes} bytes); scan aborted fail-closed."
            ),
            file_path=file_path,
            offset=0,
            cwe="CWE-400",
        )
        return FileScanResult(
            file_path=file_path,
            file_size=size,
            sha256=sha256_hex,
            detected_format="oversized",
            scanners_run=("engine",),
            findings=(finding,),
            duration_ms=duration_ms,
        )

    findings: list[Finding] = []
    if format_hint is not None:
        detected_format = format_hint
        expected: str | None = None
        mismatch = False
    else:
        detected_format, expected, mismatch = detect_format(file_path, data[:4096], active_policy)
        # Also detect prepended polyglot ZIPs whose PK signature appears deeper than 4 KiB
        if (
            detected_format == "pickle"
            and expected == "pytorch"
            and b"PK\x05\x06" in data
            and b"PK\x03\x04" in data
        ):
            detected_format = "pytorch_zip"

    if mismatch and expected is not None:
        findings.append(
            Finding(
                rule_id="MLA-ENG-002",
                severity=Severity.HIGH,
                scanner="engine",
                title="File extension contradicts detected magic bytes",
                message=(
                    f"Extension implies '{expected}' format, but magic bytes identify "
                    f"'{detected_format}' (possible disguised payload)."
                ),
                file_path=file_path,
                offset=0,
                evidence=f"expected={expected}, detected={detected_format}",
                remediation="Inspect the artifact origin before loading; do not trust extensions.",
                cwe="CWE-434",
            )
        )

    scanners_run, scanner_findings = _dispatch_bytes(
        data=data,
        detected_format=detected_format,
        file_path=file_path,
        policy=active_policy,
    )
    findings.extend(scanner_findings)
    duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

    return FileScanResult(
        file_path=file_path,
        file_size=size,
        sha256=sha256_hex,
        detected_format=detected_format,
        scanners_run=scanners_run,
        findings=tuple(findings),
        duration_ms=duration_ms,
    )


def scan_file(
    path: str | Path,
    policy: ScanPolicy | None = None,
    display_path: str | None = None,
) -> FileScanResult:
    """Scan a single file on disk with a pre-stat max-file-size gate."""
    start_ns = time.perf_counter_ns()
    active_policy = policy or ScanPolicy()
    file_path = Path(path)
    label = display_path if display_path is not None else str(file_path)

    stat_info = file_path.stat()
    if stat_info.st_size > active_policy.max_file_size_bytes:
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        finding = Finding(
            rule_id="MLA-ENG-001",
            severity=Severity.HIGH,
            scanner="engine",
            title="File exceeds maximum policy file size cap (pre-stat check)",
            message=(
                f"File size {stat_info.st_size} bytes exceeds max_file_size_bytes "
                f"({active_policy.max_file_size_bytes} bytes); skipped before reading "
                "to prevent memory exhaustion."
            ),
            file_path=label,
            offset=0,
            evidence=f"st_size={stat_info.st_size}",
            remediation="Increase --max-file-size explicitly if auditing trusted large weights.",
            cwe="CWE-400",
        )
        return FileScanResult(
            file_path=label,
            file_size=stat_info.st_size,
            sha256="SKIPPED_MAX_FILE_SIZE",
            detected_format="oversized",
            scanners_run=("engine",),
            findings=(finding,),
            duration_ms=duration_ms,
        )

    data = file_path.read_bytes()
    return scan_bytes(data=data, file_path=label, policy=active_policy)


def _discover_model_files(root: Path) -> list[Path]:
    """Recursively collect supported model files in deterministic sorted order."""
    discovered: list[Path] = []
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        if candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
            discovered.append(candidate)
    return discovered


def scan_path(
    target: str | Path,
    policy: ScanPolicy | None = None,
) -> ScanReport:
    """Scan a single file or recursively scan a directory of AI/ML artifacts."""
    active_policy = policy or ScanPolicy()
    target_path = Path(target)
    if not target_path.exists():
        raise FileNotFoundError(f"Scan target does not exist: {target}")

    results: list[FileScanResult] = []
    if target_path.is_file():
        results.append(scan_file(target_path, policy=active_policy, display_path=target_path.name))
        report_target = target_path.name
    elif target_path.is_dir():
        files = _discover_model_files(target_path)
        for item in files:
            rel_label = item.relative_to(target_path).as_posix()
            results.append(scan_file(item, policy=active_policy, display_path=rel_label))
        report_target = target_path.name or str(target_path)
    else:
        raise ValueError(f"Scan target is neither a regular file nor a directory: {target}")

    return ScanReport.create(
        target=report_target,
        results=tuple(results),
        policy=active_policy,
    )
