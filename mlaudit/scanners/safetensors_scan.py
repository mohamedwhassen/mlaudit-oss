"""Strict fail-closed binary header and tensor layout scanner for SafeTensors files."""

from __future__ import annotations

import json
import math
import re
import struct
from typing import Any

from mlaudit.models import Finding, ScanPolicy, Severity

SCANNER_NAME = "safetensors"

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "C64": 8,
}

SUSPICIOUS_METADATA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Jinja2 SSTI dunder gadget",
        re.compile(
            r"__(?:class|mro|subclasses|globals|builtins|import|init|reduce|reduce_ex)__",
            re.IGNORECASE,
        ),
    ),
    (
        "Path traversal sequence",
        re.compile(r"(?:\.\./|\.\.\\|%2e%2e)", re.IGNORECASE),
    ),
)

POLYGLOT_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x7fELF", "ELF binary"),
    (b"MZ", "PE executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE binary"),
    (b"#!", "script shebang"),
    (b"\x80\x02", "Python pickle protocol 2"),
    (b"\x80\x03", "Python pickle protocol 3"),
    (b"\x80\x04", "Python pickle protocol 4"),
    (b"\x80\x05", "Python pickle protocol 5"),
)


class _DuplicateKeyCollector:
    """JSON object_pairs_hook that records every duplicate key across nested objects."""

    def __init__(self) -> None:
        self.duplicates: list[str] = []

    def hook(self, pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                self.duplicates.append(key)
            result[key] = value
        return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Disallowed non-standard JSON constant: {token}")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _detect_polyglot_signature(trailing: bytes) -> str | None:
    stripped = trailing.lstrip(b"\x00 \t\r\n")
    for sig, label in POLYGLOT_SIGNATURES:
        if trailing.startswith(sig) or stripped.startswith(sig):
            return label
    return None


def scan_safetensors_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
) -> list[Finding]:
    """Validate SafeTensors binary header, JSON uniqueness, metadata, and tensor offsets."""
    active_policy = policy or ScanPolicy()
    findings: list[Finding] = []
    total_size = len(data)

    def add_finding(
        rule_id: str,
        severity: Severity,
        title: str,
        message: str,
        offset: int | None = None,
        evidence: str | None = None,
        cwe: str = "CWE-20",
    ) -> None:
        findings.append(
            Finding(
                rule_id=rule_id,
                severity=severity,
                scanner=SCANNER_NAME,
                title=title,
                message=message,
                file_path=file_path,
                offset=offset,
                evidence=evidence,
                remediation=(
                    "Re-export the model with an official SafeTensors serializer and verify "
                    "its cryptographic hash before loading."
                ),
                cwe=cwe,
            )
        )

    if total_size < 8:
        add_finding(
            rule_id="MLA-SFT-001",
            severity=Severity.CRITICAL,
            title="Truncated SafeTensors header prefix",
            message=(
                f"File is only {total_size} bytes; SafeTensors requires at least an "
                "8-byte little-endian uint64 header length prefix."
            ),
            offset=0,
        )
        return findings

    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0:
        add_finding(
            rule_id="MLA-SFT-002",
            severity=Severity.CRITICAL,
            title="Empty SafeTensors header",
            message="Header length prefix is 0 bytes.",
            offset=0,
        )
        return findings

    if header_len > active_policy.max_header_size_bytes:
        add_finding(
            rule_id="MLA-SFT-002",
            severity=Severity.CRITICAL,
            title="SafeTensors header length exceeds safety cap",
            message=(
                f"Declared header length {header_len} bytes exceeds policy cap "
                f"{active_policy.max_header_size_bytes} bytes (potential DoS or uint64 overflow)."
            ),
            offset=0,
            evidence=f"header_len={header_len}",
            cwe="CWE-400",
        )
        return findings

    if 8 + header_len > total_size:
        add_finding(
            rule_id="MLA-SFT-003",
            severity=Severity.CRITICAL,
            title="SafeTensors header length overflows file size",
            message=(
                f"Declared header spans 8 + {header_len} = {8 + header_len} bytes, "
                f"exceeding actual file size {total_size} bytes."
            ),
            offset=0,
            evidence=f"header_len={header_len}, file_size={total_size}",
            cwe="CWE-125",
        )
        return findings

    header_bytes = data[8 : 8 + header_len]
    if b"\x00" in header_bytes:
        add_finding(
            rule_id="MLA-SFT-004",
            severity=Severity.CRITICAL,
            title="Null byte inside SafeTensors JSON header",
            message="Header bytes contain embedded NUL (0x00) bytes.",
            offset=8 + header_bytes.index(b"\x00"),
        )
        return findings

    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        add_finding(
            rule_id="MLA-SFT-004",
            severity=Severity.CRITICAL,
            title="Invalid UTF-8 in SafeTensors header",
            message=f"Header is not valid UTF-8: {exc}",
            offset=8,
        )
        return findings

    collector = _DuplicateKeyCollector()
    try:
        parsed = json.loads(
            header_text,
            object_pairs_hook=collector.hook,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        add_finding(
            rule_id="MLA-SFT-004",
            severity=Severity.CRITICAL,
            title="Malformed SafeTensors JSON header",
            message=f"Strict JSON parsing failed: {exc}",
            offset=8,
        )
        return findings

    if collector.duplicates:
        unique_dups = sorted(set(collector.duplicates))
        add_finding(
            rule_id="MLA-SFT-005",
            severity=Severity.CRITICAL,
            title="Duplicate JSON key in SafeTensors header",
            message=(
                f"Header contains duplicate JSON key(s) ({', '.join(unique_dups)}), "
                "enabling parser-differential smuggling across runtimes."
            ),
            offset=8,
            evidence=f"duplicates={unique_dups}",
            cwe="CWE-436",
        )

    if not isinstance(parsed, dict):
        add_finding(
            rule_id="MLA-SFT-004",
            severity=Severity.CRITICAL,
            title="Non-object SafeTensors JSON header",
            message=f"Expected top-level JSON object, got {type(parsed).__name__}.",
            offset=8,
        )
        return findings

    data_section_start = 8 + header_len
    data_section_len = total_size - data_section_start

    # Validate __metadata__ if present
    if "__metadata__" in parsed:
        meta = parsed["__metadata__"]
        if not isinstance(meta, dict):
            add_finding(
                rule_id="MLA-SFT-006",
                severity=Severity.HIGH,
                title="Invalid SafeTensors __metadata__ type",
                message=(
                    f"__metadata__ must be a JSON object of string->string pairs, "
                    f"got {type(meta).__name__}."
                ),
                offset=8,
            )
        else:
            for meta_key, meta_val in meta.items():
                if not isinstance(meta_key, str) or not isinstance(meta_val, str):
                    add_finding(
                        rule_id="MLA-SFT-006",
                        severity=Severity.HIGH,
                        title="Non-string __metadata__ value in SafeTensors header",
                        message=(
                            f"__metadata__ entry '{meta_key}' has non-string value of type "
                            f"{type(meta_val).__name__}."
                        ),
                        offset=8,
                        evidence=f"{meta_key}={meta_val!r}",
                    )
                    continue
                for label, pattern in SUSPICIOUS_METADATA_PATTERNS:
                    if pattern.search(meta_val):
                        add_finding(
                            rule_id="MLA-SFT-007",
                            severity=Severity.HIGH,
                            title=f"Suspicious SafeTensors __metadata__ payload ({label})",
                            message=(
                                f"__metadata__['{meta_key}'] matched suspicious pattern: {label}."
                            ),
                            offset=8,
                            evidence=f"{meta_key}={meta_val[:120]!r}",
                            cwe="CWE-94",
                        )

    # Validate tensor descriptors and collect intervals
    intervals: list[tuple[int, int, str]] = []
    declared_order: list[tuple[int, int, str]] = []

    for key, value in parsed.items():
        if key == "__metadata__":
            continue
        if not isinstance(value, dict):
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Invalid SafeTensors tensor descriptor",
                message=f"Tensor entry '{key}' must be an object, got {type(value).__name__}.",
                offset=8,
            )
            continue

        expected_keys = {"dtype", "shape", "data_offsets"}
        extra_keys = set(value.keys()) - expected_keys
        missing_keys = expected_keys - set(value.keys())
        if missing_keys:
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Incomplete SafeTensors tensor descriptor",
                message=(
                    f"Tensor '{key}' is missing required field(s): "
                    f"{', '.join(sorted(missing_keys))}."
                ),
                offset=8,
            )
            continue
        if extra_keys:
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.MEDIUM if not active_policy.strict else Severity.HIGH,
                title="Unexpected extra fields in SafeTensors tensor descriptor",
                message=(
                    f"Tensor '{key}' contains non-standard field(s): "
                    f"{', '.join(sorted(extra_keys))}."
                ),
                offset=8,
            )

        dtype = value["dtype"]
        shape = value["shape"]
        offsets = value["data_offsets"]

        if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Unsupported SafeTensors tensor dtype",
                message=f"Tensor '{key}' specifies invalid dtype: {dtype!r}.",
                offset=8,
            )
            continue

        if not isinstance(shape, list) or not all(_is_strict_int(d) and d >= 0 for d in shape):
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Invalid SafeTensors tensor shape",
                message=f"Tensor '{key}' specifies invalid shape: {shape!r}.",
                offset=8,
            )
            continue

        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_strict_int(offsets[0])
            or not _is_strict_int(offsets[1])
            or offsets[0] < 0
            or offsets[1] < 0
        ):
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Invalid SafeTensors data_offsets",
                message=f"Tensor '{key}' has malformed data_offsets: {offsets!r}.",
                offset=8,
            )
            continue

        start, end = int(offsets[0]), int(offsets[1])
        if start > end:
            add_finding(
                rule_id="MLA-SFT-008",
                severity=Severity.CRITICAL,
                title="Non-monotonic SafeTensors data_offsets",
                message=f"Tensor '{key}' has inverted data_offsets [{start}, {end}] (start > end).",
                offset=data_section_start,
                evidence=f"{key}: [{start}, {end}]",
            )
            continue

        if end > data_section_len:
            add_finding(
                rule_id="MLA-SFT-009",
                severity=Severity.CRITICAL,
                title="SafeTensors data_offsets out of bounds",
                message=(
                    f"Tensor '{key}' end offset {end} exceeds data buffer length "
                    f"{data_section_len}."
                ),
                offset=data_section_start,
                evidence=f"{key}: [{start}, {end}] > {data_section_len}",
                cwe="CWE-125",
            )
            continue

        elem_count = math.prod(shape) if shape else 1
        expected_nbytes = elem_count * DTYPE_SIZES[dtype]
        actual_nbytes = end - start
        if actual_nbytes != expected_nbytes:
            add_finding(
                rule_id="MLA-SFT-010",
                severity=Severity.CRITICAL,
                title="SafeTensors tensor size mismatch",
                message=(
                    f"Tensor '{key}' declares shape {shape} ({dtype}) requiring "
                    f"{expected_nbytes} bytes, but data_offsets spans {actual_nbytes} bytes."
                ),
                offset=data_section_start + start,
                evidence=f"{key}: expected={expected_nbytes}, actual={actual_nbytes}",
            )

        intervals.append((start, end, key))
        declared_order.append((start, end, key))

    # Check overlaps, gaps, and trailing polyglot bytes across sorted intervals
    intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    prev_end = 0
    prev_name = "<start>"

    for idx, (start, end, name) in enumerate(intervals):
        if idx == 0 and start > 0:
            add_finding(
                rule_id="MLA-SFT-012",
                severity=Severity.HIGH,
                title="Unreferenced leading gap in SafeTensors data section",
                message=(
                    f"First tensor '{name}' starts at byte offset {start} instead of 0, "
                    f"leaving {start} unreferenced hidden bytes."
                ),
                offset=data_section_start,
                evidence=f"gap=[0, {start}]",
            )
        elif idx > 0:
            if start < prev_end:
                add_finding(
                    rule_id="MLA-SFT-011",
                    severity=Severity.CRITICAL,
                    title="Overlapping SafeTensors tensor data_offsets",
                    message=(
                        f"Tensor '{name}' [{start}, {end}] overlaps previous tensor "
                        f"'{prev_name}' ending at {prev_end}."
                    ),
                    offset=data_section_start + start,
                    evidence=f"{prev_name}..{prev_end} overlaps {name} [{start}, {end}]",
                    cwe="CWE-119",
                )
            elif start > prev_end:
                add_finding(
                    rule_id="MLA-SFT-012",
                    severity=Severity.HIGH,
                    title="Unreferenced hidden gap between SafeTensors tensors",
                    message=(
                        f"Found {start - prev_end} unreferenced bytes between tensor "
                        f"'{prev_name}' (end {prev_end}) and '{name}' (start {start})."
                    ),
                    offset=data_section_start + prev_end,
                    evidence=f"gap=[{prev_end}, {start}]",
                )
        if end > prev_end:
            prev_end = end
            prev_name = name

    # Check non-monotonic declaration order in strict mode
    if active_policy.strict and len(declared_order) > 1:
        for i in range(1, len(declared_order)):
            if declared_order[i][0] < declared_order[i - 1][0]:
                add_finding(
                    rule_id="MLA-SFT-014",
                    severity=Severity.MEDIUM,
                    title="Non-monotonic tensor offset declaration order",
                    message=(
                        f"Tensor '{declared_order[i][2]}' starts at {declared_order[i][0]} "
                        f"after '{declared_order[i - 1][2]}' at {declared_order[i - 1][0]}."
                    ),
                    offset=8,
                )
                break

    # Trailing polyglot bytes after final tensor offset
    max_tensor_end = prev_end if intervals else 0
    if max_tensor_end < data_section_len:
        trailing_offset = data_section_start + max_tensor_end
        trailing_bytes = data[trailing_offset:]
        polyglot_type = _detect_polyglot_signature(trailing_bytes)
        severity = Severity.CRITICAL if polyglot_type else Severity.HIGH
        detail = (
            f" Matches embedded {polyglot_type} signature."
            if polyglot_type
            else " Unreferenced trailing bytes may conceal polyglot payloads."
        )
        add_finding(
            rule_id="MLA-SFT-013",
            severity=severity,
            title="Trailing polyglot bytes after SafeTensors tensor buffer",
            message=(
                f"Found {len(trailing_bytes)} trailing bytes beyond final tensor offset "
                f"{max_tensor_end}.{detail}"
            ),
            offset=trailing_offset,
            evidence=f"trailing_bytes={len(trailing_bytes)}",
            cwe="CWE-434",
        )

    return findings
