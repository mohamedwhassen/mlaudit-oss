"""SARIF 2.1.0 exporter for GitHub Code Scanning and CI pipelines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mlaudit.models import REPO_URL, FileScanResult, Finding, ScanReport

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"


def _finding_fingerprint(finding: Finding, file_sha256: str) -> str:
    raw = "|".join(
        [
            finding.rule_id,
            finding.file_path,
            finding.member or "",
            str(finding.offset if finding.offset is not None else -1),
            finding.evidence or "",
            file_sha256,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_rule_descriptor(finding: Finding) -> dict[str, Any]:
    tags = ["security", "ml-supply-chain", f"scanner/{finding.scanner}"]
    if finding.cwe:
        tags.append(finding.cwe)
    rule: dict[str, Any] = {
        "id": finding.rule_id,
        "name": finding.rule_id.replace("-", ""),
        "shortDescription": {"text": finding.title},
        "defaultConfiguration": {"level": finding.severity.sarif_level},
        "properties": {
            "tags": tags,
            "security-severity": _severity_score(finding.severity.value),
        },
    }
    if finding.remediation:
        rule["help"] = {"text": finding.remediation}
    return rule


def _severity_score(severity_name: str) -> str:
    scores = {
        "CRITICAL": "9.8",
        "HIGH": "8.0",
        "MEDIUM": "5.5",
        "LOW": "3.0",
        "INFO": "1.0",
    }
    return scores.get(severity_name, "5.0")


def _build_sarif_result(finding: Finding, file_result: FileScanResult) -> dict[str, Any]:
    artifact_uri = finding.file_path.replace("\\", "/")
    message_text = finding.message
    if finding.member:
        message_text = f"[{finding.member}] {message_text}"

    region: dict[str, Any] = {}
    if finding.offset is not None:
        region["byteOffset"] = finding.offset

    physical_location: dict[str, Any] = {
        "artifactLocation": {"uri": artifact_uri},
    }
    if region:
        physical_location["region"] = region

    properties: dict[str, Any] = {
        "severity": finding.severity.value,
        "scanner": finding.scanner,
        "fileSha256": file_result.sha256,
        "detectedFormat": file_result.detected_format,
    }
    if finding.member is not None:
        properties["member"] = finding.member
    if finding.evidence is not None:
        properties["evidence"] = finding.evidence
    if finding.cwe is not None:
        properties["cwe"] = finding.cwe

    return {
        "ruleId": finding.rule_id,
        "level": finding.severity.sarif_level,
        "message": {"text": message_text},
        "locations": [{"physicalLocation": physical_location}],
        "partialFingerprints": {
            "primaryLocationHash": _finding_fingerprint(finding, file_result.sha256),
        },
        "properties": properties,
    }


def report_to_sarif(report: ScanReport) -> dict[str, Any]:
    """Convert a ScanReport into a valid SARIF 2.1.0 document dict."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []

    for file_result in report.results:
        for finding in file_result.findings:
            if finding.rule_id not in rules_by_id:
                rules_by_id[finding.rule_id] = _build_rule_descriptor(finding)
            sarif_results.append(_build_sarif_result(finding, file_result))

    ordered_rules = [rules_by_id[rid] for rid in sorted(rules_by_id)]

    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": report.tool_name,
                        "version": report.tool_version,
                        "informationUri": REPO_URL,
                        "rules": ordered_rules,
                    }
                },
                "results": sarif_results,
                "properties": {
                    "reportSha256": report.report_sha256,
                    "target": report.target,
                    "totalFiles": report.total_files,
                    "totalFindings": report.total_findings,
                    "passed": not report.has_failures,
                },
            }
        ],
    }


def write_sarif(report: ScanReport, output_path: str | Path) -> Path:
    """Serialize a ScanReport to a SARIF 2.1.0 JSON file."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = report_to_sarif(report)
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return destination
