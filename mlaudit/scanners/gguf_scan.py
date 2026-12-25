"""Static fail-closed binary header and metadata scanner for GGUF v2/v3 model files."""

from __future__ import annotations

import re
import struct

from mlaudit.models import Finding, ScanPolicy, Severity

SCANNER_NAME = "gguf"
GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})

# GGUF scalar type codes -> byte width
SCALAR_TYPE_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# Vocabulary array keys contain raw BPE/SentencePiece tokens (including English words
# like "import" or "eval") and must not trigger word-level SSTI false positives.
VOCAB_ARRAY_KEYS: frozenset[str] = frozenset(
    {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
    }
)

# Jinja2 SSTI gadget signatures
SSTI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Python dunder traversal gadget",
        re.compile(
            r"__(?:class|mro|subclasses|globals|builtins|import|init|base|bases|"
            r"dict|code|closure|func|self|getattribute|reduce|reduce_ex)__",
            re.IGNORECASE,
        ),
    ),
    (
        "Jinja2 global gadget object (cycler/joiner/lipsum)",
        re.compile(r"\b(?:cycler|joiner|lipsum)\b", re.IGNORECASE),
    ),
    (
        "Jinja2 namespace gadget access",
        re.compile(
            r"(?:\bnamespace\s*(?:\.|\[|\|)|\{\{[^}]*\bnamespace\b[^}]*\}\})",
            re.IGNORECASE,
        ),
    ),
    (
        "Jinja2 attr filter or hex-escaped underscore bypass",
        re.compile(r"(?:\|\s*attr\s*\(|\\x5f\\x5f|\\u005f\\u005f)", re.IGNORECASE),
    ),
    (
        "Command or code execution primitive",
        re.compile(
            r"(?:\bos\.popen\b|\bos\.system\b|\bsubprocess\b|\bpopen\s*\(|\beval\s*\(|"
            r"\bexec\s*\(|\bcompile\s*\(|\bimportlib\b|\bgetattr\s*\(|\bsetattr\s*\(|"
            r"\bopen\s*\(|_TemplateReference__context)",
            re.IGNORECASE,
        ),
    ),
    (
        "Jinja2 import/include directive or Python import",
        re.compile(
            r"(?:\{%\s*(?:import|from|include|extends)\b|"
            r"\{\{[^}]*\bimport\b[^}]*\}\})",
            re.IGNORECASE,
        ),
    ),
)

PATH_TRAVERSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Relative directory traversal", re.compile(r"(?:\.\./|\.\.\\|%2e%2e)", re.IGNORECASE)),
    (
        "Sensitive absolute filesystem path",
        re.compile(r"(?:/etc/(?:passwd|shadow|hosts|sudoers)|/root/|[A-Za-z]:\\Windows\\)", re.I),
    ),
    ("UNC network share path", re.compile(r"\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.$ -]+")),
)


class _GGUFParseError(Exception):
    """Internal fail-closed parser error carrying rule metadata."""

    def __init__(self, rule_id: str, title: str, message: str, offset: int) -> None:
        super().__init__(message)
        self.rule_id = rule_id
        self.title = title
        self.message = message
        self.offset = offset


class _GGUFReader:
    """Bounds-checked little-endian binary reader for GGUF headers and KV metadata."""

    def __init__(self, data: bytes, policy: ScanPolicy) -> None:
        self.data = data
        self.size = len(data)
        self.pos = 0
        self.policy = policy

    def read_bytes(self, n: int, context: str) -> bytes:
        if n < 0 or self.pos + n > self.size:
            raise _GGUFParseError(
                rule_id="MLA-GGUF-008",
                title="Truncated GGUF binary stream",
                message=(
                    f"Unexpected EOF while reading {n} bytes for {context} at offset {self.pos}."
                ),
                offset=self.pos,
            )
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def read_u32(self, context: str) -> int:
        raw = self.read_bytes(4, context)
        val: int = struct.unpack("<I", raw)[0]
        return val

    def read_u64(self, context: str) -> int:
        raw = self.read_bytes(8, context)
        val: int = struct.unpack("<Q", raw)[0]
        return val

    def read_string_bytes(self, context: str) -> tuple[bytes, int]:
        start_offset = self.pos
        str_len = self.read_u64(f"{context} string length")
        if str_len > self.policy.max_gguf_string_bytes:
            raise _GGUFParseError(
                rule_id="MLA-GGUF-003",
                title="GGUF string length exceeds safety cap",
                message=(
                    f"String length {str_len} for {context} exceeds policy cap "
                    f"{self.policy.max_gguf_string_bytes} bytes."
                ),
                offset=start_offset,
            )
        raw = self.read_bytes(str_len, f"{context} string bytes")
        return raw, start_offset

    def skip_bytes(self, n: int, context: str) -> None:
        if n < 0 or self.pos + n > self.size:
            raise _GGUFParseError(
                rule_id="MLA-GGUF-008",
                title="Truncated GGUF binary stream",
                message=(
                    f"Unexpected EOF while skipping {n} bytes for {context} at offset {self.pos}."
                ),
                offset=self.pos,
            )
        self.pos += n


def _inspect_string_value(
    key: str,
    text: str,
    offset: int,
    file_path: str,
    findings: list[Finding],
    is_vocab_array: bool = False,
) -> None:
    """Inspect a decoded GGUF metadata string for SSTI gadgets and path traversal."""
    is_chat_template = key == "tokenizer.chat_template" or key.startswith(
        "tokenizer.chat_template."
    )
    has_jinja_syntax = "{{" in text or "{%" in text or "{#" in text

    if "\x00" in text:
        findings.append(
            Finding(
                rule_id="MLA-GGUF-007",
                severity=Severity.HIGH,
                scanner=SCANNER_NAME,
                title="Null byte inside GGUF metadata string",
                message=f"Metadata key '{key}' contains embedded NUL (0x00) byte(s).",
                file_path=file_path,
                offset=offset,
                evidence=f"{key}={text[:120]!r}",
                cwe="CWE-158",
            )
        )

    if is_vocab_array:
        # For raw BPE vocabulary arrays, only flag explicit Jinja SSTI expressions.
        if has_jinja_syntax:
            for label, pattern in SSTI_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        Finding(
                            rule_id="MLA-GGUF-006",
                            severity=Severity.CRITICAL,
                            scanner=SCANNER_NAME,
                            title=f"Jinja2 SSTI gadget in GGUF vocabulary ({label})",
                            message=(
                                f"Metadata array '{key}' contains suspicious Jinja2 template "
                                f"payload matching {label}."
                            ),
                            file_path=file_path,
                            offset=offset,
                            evidence=f"{key}={text[:140]!r}",
                            remediation=(
                                "Inspect and strip untrusted Jinja2 templates before rendering "
                                "with llama.cpp, HuggingFace tokenizers, or Jinja2."
                            ),
                            cwe="CWE-1336",
                        )
                    )
                    break
        return

    # Full SSTI inspection on chat_template or any metadata string with Jinja delimiters
    if is_chat_template or has_jinja_syntax:
        matched_labels: list[str] = []
        for label, pattern in SSTI_PATTERNS:
            if pattern.search(text):
                matched_labels.append(label)
        if matched_labels:
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-006",
                    severity=Severity.CRITICAL,
                    scanner=SCANNER_NAME,
                    title="Jinja2 SSTI gadget detected in GGUF metadata",
                    message=(
                        f"Metadata key '{key}' contains Jinja2 Server-Side Template Injection "
                        f"indicators: {', '.join(matched_labels)}."
                    ),
                    file_path=file_path,
                    offset=offset,
                    evidence=f"{key}={text[:160]!r}",
                    remediation=(
                        "Do not render untrusted GGUF chat templates with unsandboxed Jinja2. "
                        "Replace tokenizer.chat_template with a verified static template."
                    ),
                    cwe="CWE-1336",
                )
            )
    else:
        # Even without Jinja delimiters, flag explicit Python dunder chains or os.popen/subprocess
        # inside general metadata strings.
        for label, pattern in (SSTI_PATTERNS[0], SSTI_PATTERNS[4]):
            if pattern.search(text):
                findings.append(
                    Finding(
                        rule_id="MLA-GGUF-006",
                        severity=Severity.HIGH,
                        scanner=SCANNER_NAME,
                        title=f"Suspicious code execution gadget in GGUF metadata ({label})",
                        message=f"Metadata key '{key}' matched {label}.",
                        file_path=file_path,
                        offset=offset,
                        evidence=f"{key}={text[:160]!r}",
                        cwe="CWE-94",
                    )
                )
                break

    for label, pattern in PATH_TRAVERSAL_PATTERNS:
        if pattern.search(text):
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-007",
                    severity=Severity.HIGH,
                    scanner=SCANNER_NAME,
                    title=f"Path traversal pattern in GGUF metadata ({label})",
                    message=f"Metadata key '{key}' contains {label.lower()} sequence.",
                    file_path=file_path,
                    offset=offset,
                    evidence=f"{key}={text[:160]!r}",
                    remediation="Sanitize GGUF metadata fields before using them in file paths.",
                    cwe="CWE-22",
                )
            )
            break


def _parse_kv_value(
    reader: _GGUFReader,
    key: str,
    value_type: int,
    file_path: str,
    findings: list[Finding],
    depth: int = 0,
) -> None:
    if value_type in SCALAR_TYPE_SIZES:
        reader.skip_bytes(SCALAR_TYPE_SIZES[value_type], f"KV '{key}' scalar")
        return

    if value_type == GGUF_TYPE_STRING:
        raw, offset = reader.read_string_bytes(f"KV '{key}'")
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-004",
                    severity=Severity.HIGH,
                    scanner=SCANNER_NAME,
                    title="Invalid UTF-8 in GGUF metadata string",
                    message=f"Metadata key '{key}' contains non-UTF-8 bytes.",
                    file_path=file_path,
                    offset=offset,
                    cwe="CWE-20",
                )
            )
            return
        _inspect_string_value(
            key=key,
            text=text,
            offset=offset,
            file_path=file_path,
            findings=findings,
            is_vocab_array=(depth > 0 and key in VOCAB_ARRAY_KEYS),
        )
        return

    if value_type == GGUF_TYPE_ARRAY:
        if depth >= reader.policy.max_gguf_array_depth:
            raise _GGUFParseError(
                rule_id="MLA-GGUF-003",
                title="GGUF nested array depth limit exceeded",
                message=(
                    f"Metadata key '{key}' exceeded maximum array nesting depth "
                    f"{reader.policy.max_gguf_array_depth}."
                ),
                offset=reader.pos,
            )
        elem_type = reader.read_u32(f"KV '{key}' array element type")
        count = reader.read_u64(f"KV '{key}' array count")
        if count > reader.policy.max_gguf_array_elements:
            raise _GGUFParseError(
                rule_id="MLA-GGUF-003",
                title="GGUF array element count exceeds safety cap",
                message=(
                    f"Metadata array '{key}' declares {count} elements, exceeding policy cap "
                    f"{reader.policy.max_gguf_array_elements}."
                ),
                offset=reader.pos,
            )
        if elem_type in SCALAR_TYPE_SIZES:
            reader.skip_bytes(count * SCALAR_TYPE_SIZES[elem_type], f"KV '{key}' scalar array")
            return
        if elem_type not in (GGUF_TYPE_STRING, GGUF_TYPE_ARRAY):
            raise _GGUFParseError(
                rule_id="MLA-GGUF-004",
                title="Invalid GGUF array element type",
                message=f"Metadata array '{key}' has unknown element type code {elem_type}.",
                offset=reader.pos,
            )
        for _ in range(count):
            _parse_kv_value(
                reader=reader,
                key=key,
                value_type=elem_type,
                file_path=file_path,
                findings=findings,
                depth=depth + 1,
            )
        return

    raise _GGUFParseError(
        rule_id="MLA-GGUF-004",
        title="Invalid GGUF metadata value type",
        message=f"Metadata key '{key}' declared unknown value type code {value_type}.",
        offset=reader.pos,
    )


def scan_gguf_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
) -> list[Finding]:
    """Parse and audit a GGUF v2/v3 model header, KV pairs, and tensor info headers."""
    active_policy = policy or ScanPolicy()
    findings: list[Finding] = []

    if len(data) < 24:
        findings.append(
            Finding(
                rule_id="MLA-GGUF-001",
                severity=Severity.CRITICAL,
                scanner=SCANNER_NAME,
                title="Truncated GGUF header",
                message=f"File is {len(data)} bytes; GGUF header requires at least 24 bytes.",
                file_path=file_path,
                offset=0,
                cwe="CWE-20",
            )
        )
        return findings

    if data[:4] != GGUF_MAGIC:
        findings.append(
            Finding(
                rule_id="MLA-GGUF-001",
                severity=Severity.CRITICAL,
                scanner=SCANNER_NAME,
                title="Invalid GGUF magic bytes",
                message=f"Expected magic b'GGUF', got {data[:4]!r}.",
                file_path=file_path,
                offset=0,
                cwe="CWE-20",
            )
        )
        return findings

    reader = _GGUFReader(data, active_policy)
    reader.pos = 4

    try:
        version = reader.read_u32("GGUF version")
        if version not in SUPPORTED_VERSIONS:
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-001",
                    severity=Severity.CRITICAL,
                    scanner=SCANNER_NAME,
                    title="Unsupported or invalid GGUF version",
                    message=(
                        f"GGUF version {version} is not in supported versions "
                        f"{sorted(SUPPORTED_VERSIONS)}."
                    ),
                    file_path=file_path,
                    offset=4,
                    evidence=f"version={version}",
                    cwe="CWE-20",
                )
            )
            return findings

        tensor_count = reader.read_u64("tensor_count")
        kv_count = reader.read_u64("metadata_kv_count")

        if tensor_count > active_policy.max_gguf_tensor_count:
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-002",
                    severity=Severity.CRITICAL,
                    scanner=SCANNER_NAME,
                    title="GGUF tensor_count exceeds safety cap",
                    message=(
                        f"Declared tensor_count {tensor_count} exceeds policy cap "
                        f"{active_policy.max_gguf_tensor_count} (potential DoS/overflow)."
                    ),
                    file_path=file_path,
                    offset=8,
                    evidence=f"tensor_count={tensor_count}",
                    cwe="CWE-400",
                )
            )
            return findings

        if kv_count > active_policy.max_gguf_kv_count:
            findings.append(
                Finding(
                    rule_id="MLA-GGUF-003",
                    severity=Severity.CRITICAL,
                    scanner=SCANNER_NAME,
                    title="GGUF metadata_kv_count exceeds safety cap",
                    message=(
                        f"Declared metadata_kv_count {kv_count} exceeds policy cap "
                        f"{active_policy.max_gguf_kv_count} (potential DoS/overflow)."
                    ),
                    file_path=file_path,
                    offset=16,
                    evidence=f"kv_count={kv_count}",
                    cwe="CWE-400",
                )
            )
            return findings

        seen_keys: set[str] = set()
        for idx in range(kv_count):
            raw_key, key_offset = reader.read_string_bytes(f"KV key #{idx}")
            try:
                key = raw_key.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise _GGUFParseError(
                    rule_id="MLA-GGUF-004",
                    title="Invalid UTF-8 in GGUF metadata key",
                    message=f"Metadata key #{idx} is not valid UTF-8: {exc}",
                    offset=key_offset,
                ) from exc

            if key in seen_keys:
                findings.append(
                    Finding(
                        rule_id="MLA-GGUF-005",
                        severity=Severity.HIGH,
                        scanner=SCANNER_NAME,
                        title="Duplicate GGUF metadata key",
                        message=(
                            f"Metadata key '{key}' appears more than once in GGUF header "
                            "(parser-differential risk)."
                        ),
                        file_path=file_path,
                        offset=key_offset,
                        evidence=f"key={key}",
                        cwe="CWE-436",
                    )
                )
            seen_keys.add(key)

            value_type = reader.read_u32(f"KV '{key}' value_type")
            _parse_kv_value(
                reader=reader,
                key=key,
                value_type=value_type,
                file_path=file_path,
                findings=findings,
            )

        # Validate tensor info table headers if tensors are declared
        for t_idx in range(tensor_count):
            _name_raw, t_offset = reader.read_string_bytes(f"tensor #{t_idx} name")
            n_dims = reader.read_u32(f"tensor #{t_idx} n_dims")
            if n_dims > 16:
                raise _GGUFParseError(
                    rule_id="MLA-GGUF-002",
                    title="Excessive GGUF tensor dimensions",
                    message=f"Tensor #{t_idx} declares {n_dims} dimensions (max allowed: 16).",
                    offset=t_offset,
                )
            reader.skip_bytes(n_dims * 8, f"tensor #{t_idx} dims")
            reader.skip_bytes(4 + 8, f"tensor #{t_idx} type and offset")

    except _GGUFParseError as err:
        findings.append(
            Finding(
                rule_id=err.rule_id,
                severity=Severity.CRITICAL,
                scanner=SCANNER_NAME,
                title=err.title,
                message=err.message,
                file_path=file_path,
                offset=err.offset,
                cwe="CWE-20",
            )
        )

    return findings
