"""Strictly typed data models for mlaudit findings, policies, and scan reports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

TOOL_NAME = "mlaudit"
TOOL_VERSION = "0.1.0"
REPO_URL = "https://github.com/mohamedwhassen/mlaudit-oss"


class Severity(str, Enum):
    """Normalized severity levels for security findings."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        """Numeric ordering where higher means more severe."""
        order = {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }
        return order[self]

    @property
    def sarif_level(self) -> str:
        """Map severity to SARIF 2.1.0 result level."""
        if self in (Severity.CRITICAL, Severity.HIGH):
            return "error"
        if self is Severity.MEDIUM:
            return "warning"
        return "note"

    def meets_threshold(self, threshold: Severity) -> bool:
        """Return True if this severity is at or above the threshold."""
        return self.rank >= threshold.rank


@dataclass(frozen=True)
class Finding:
    """Single static security finding discovered in a model artifact."""

    rule_id: str
    severity: Severity
    scanner: str
    title: str
    message: str
    file_path: str
    offset: int | None = None
    member: str | None = None
    evidence: str | None = None
    remediation: str | None = None
    cwe: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding into a deterministic JSON-compatible dict."""
        data: dict[str, Any] = {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "scanner": self.scanner,
            "title": self.title,
            "message": self.message,
            "file_path": self.file_path,
        }
        if self.offset is not None:
            data["offset"] = self.offset
        if self.member is not None:
            data["member"] = self.member
        if self.evidence is not None:
            data["evidence"] = self.evidence
        if self.remediation is not None:
            data["remediation"] = self.remediation
        if self.cwe is not None:
            data["cwe"] = self.cwe
        return data


@dataclass(frozen=True)
class ScanPolicy:
    """Resource caps, strictness toggles, and failure thresholds for scanning."""

    max_file_size_bytes: int = 512 * 1024 * 1024
    max_header_size_bytes: int = 100 * 1024 * 1024
    max_gguf_kv_count: int = 100_000
    max_gguf_tensor_count: int = 1_000_000
    max_gguf_string_bytes: int = 16 * 1024 * 1024
    max_gguf_array_elements: int = 1_000_000
    max_gguf_array_depth: int = 8
    max_onnx_depth: int = 64
    max_onnx_fields: int = 2_000_000
    max_zip_entries: int = 10_000
    max_zip_uncompressed_bytes: int = 2 * 1024 * 1024 * 1024
    max_zip_compression_ratio: float = 100.0
    max_pickle_ops: int = 2_000_000
    max_pickle_stack_depth: int = 4_096
    max_pickle_streams: int = 16
    strict: bool = False
    fail_on: Severity = Severity.HIGH
    allowed_pickle_globals: frozenset[str] = field(default_factory=frozenset)

    def effective_fail_on(self) -> Severity:
        """Return effective failure threshold accounting for strict mode."""
        if self.strict and self.fail_on.rank > Severity.MEDIUM.rank:
            return Severity.MEDIUM
        return self.fail_on

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy parameters for deterministic reporting."""
        return {
            "max_file_size_bytes": self.max_file_size_bytes,
            "max_header_size_bytes": self.max_header_size_bytes,
            "max_gguf_kv_count": self.max_gguf_kv_count,
            "max_gguf_tensor_count": self.max_gguf_tensor_count,
            "max_gguf_string_bytes": self.max_gguf_string_bytes,
            "max_gguf_array_elements": self.max_gguf_array_elements,
            "max_onnx_depth": self.max_onnx_depth,
            "max_onnx_fields": self.max_onnx_fields,
            "max_zip_entries": self.max_zip_entries,
            "max_zip_uncompressed_bytes": self.max_zip_uncompressed_bytes,
            "max_zip_compression_ratio": self.max_zip_compression_ratio,
            "max_pickle_ops": self.max_pickle_ops,
            "max_pickle_stack_depth": self.max_pickle_stack_depth,
            "strict": self.strict,
            "fail_on": self.effective_fail_on().value,
            "allowed_pickle_globals": sorted(self.allowed_pickle_globals),
        }


@dataclass(frozen=True)
class FileScanResult:
    """Aggregated scan result for a single inspected artifact."""

    file_path: str
    file_size: int
    sha256: str
    detected_format: str
    scanners_run: tuple[str, ...]
    findings: tuple[Finding, ...]
    duration_ms: float

    @property
    def max_severity(self) -> Severity | None:
        """Return the highest severity among findings, or None if clean."""
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: f.severity.rank).severity

    def passed(self, fail_on: Severity = Severity.HIGH) -> bool:
        """Return True if no finding meets or exceeds fail_on."""
        return not any(f.severity.meets_threshold(fail_on) for f in self.findings)

    def canonical_dict(self) -> dict[str, Any]:
        """Deterministic dict excluding volatile timing values for hashing."""
        return {
            "file_path": self.file_path,
            "file_size": self.file_size,
            "sha256": self.sha256,
            "detected_format": self.detected_format,
            "scanners_run": list(self.scanners_run),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-compatible representation including timing metadata."""
        payload = self.canonical_dict()
        payload["max_severity"] = self.max_severity.value if self.max_severity else None
        payload["duration_ms"] = round(self.duration_ms, 3)
        return payload


def compute_report_sha256(
    target: str,
    results: tuple[FileScanResult, ...],
    policy: ScanPolicy,
    tool_name: str = TOOL_NAME,
    tool_version: str = TOOL_VERSION,
) -> str:
    """Compute a deterministic SHA-256 provenance digest for a scan report."""
    canonical_payload = {
        "tool_name": tool_name,
        "tool_version": tool_version,
        "target": target,
        "policy": policy.to_dict(),
        "results": [r.canonical_dict() for r in results],
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ScanReport:
    """Complete deterministic audit report across one or more scanned files."""

    target: str
    results: tuple[FileScanResult, ...]
    policy: ScanPolicy
    report_sha256: str
    tool_name: str = TOOL_NAME
    tool_version: str = TOOL_VERSION

    @classmethod
    def create(
        cls,
        target: str,
        results: tuple[FileScanResult, ...],
        policy: ScanPolicy,
    ) -> ScanReport:
        """Construct a ScanReport with its deterministic provenance digest."""
        digest = compute_report_sha256(
            target=target,
            results=results,
            policy=policy,
            tool_name=TOOL_NAME,
            tool_version=TOOL_VERSION,
        )
        return cls(
            target=target,
            results=results,
            policy=policy,
            report_sha256=digest,
            tool_name=TOOL_NAME,
            tool_version=TOOL_VERSION,
        )

    @property
    def total_files(self) -> int:
        return len(self.results)

    @property
    def all_findings(self) -> tuple[Finding, ...]:
        items: list[Finding] = []
        for result in self.results:
            items.extend(result.findings)
        return tuple(items)

    @property
    def total_findings(self) -> int:
        return sum(len(r.findings) for r in self.results)

    @property
    def findings_by_severity(self) -> dict[str, int]:
        counts = {sev.value: 0 for sev in Severity}
        for finding in self.all_findings:
            counts[finding.severity.value] += 1
        return counts

    @property
    def has_failures(self) -> bool:
        threshold = self.policy.effective_fail_on()
        return any(not r.passed(threshold) for r in self.results)

    @property
    def exit_code(self) -> int:
        return 1 if self.has_failures else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "target": self.target,
            "report_sha256": self.report_sha256,
            "summary": {
                "total_files": self.total_files,
                "total_findings": self.total_findings,
                "findings_by_severity": self.findings_by_severity,
                "passed": not self.has_failures,
                "exit_code": self.exit_code,
            },
            "policy": self.policy.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)
