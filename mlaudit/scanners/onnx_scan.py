"""Pure-Python protobuf wire-format security scanner for ONNX model files.

Walks ModelProto, GraphProto, NodeProto, AttributeProto, FunctionProto,
SparseTensorProto, and TensorProto without any protobuf runtime dependency,
detecting external_data path traversal (CVE-2024-27318 / CVE-2024-5187) and
malformed or cyclic wire-format bombs fail-closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mlaudit.models import Finding, ScanPolicy, Severity

SCANNER_NAME = "onnx"

# Protobuf wire types
WIRE_VARINT = 0
WIRE_64BIT = 1
WIRE_LEN = 2
WIRE_32BIT = 5

URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class _ProtobufWireError(Exception):
    """Fail-closed wire-format parsing exception."""

    def __init__(self, rule_id: str, title: str, message: str, offset: int) -> None:
        super().__init__(message)
        self.rule_id = rule_id
        self.title = title
        self.message = message
        self.offset = offset


@dataclass
class _WalkState:
    policy: ScanPolicy
    file_path: str
    findings: list[Finding]
    fields_parsed: int = 0


def _read_varint(data: bytes, pos: int, end: int) -> tuple[int, int]:
    """Decode a protobuf unsigned 64-bit varint with strict 10-byte limit."""
    result = 0
    shift = 0
    start_pos = pos
    for byte_index in range(10):
        if pos >= end:
            raise _ProtobufWireError(
                rule_id="MLA-ONNX-005",
                title="Truncated protobuf varint in ONNX model",
                message=f"Unexpected EOF inside varint starting at offset {start_pos}.",
                offset=start_pos,
            )
        byte = data[pos]
        pos += 1
        if byte_index == 9 and byte > 0x01:
            raise _ProtobufWireError(
                rule_id="MLA-ONNX-005",
                title="Overlong or overflowed protobuf varint in ONNX model",
                message=f"Varint at offset {start_pos} overflows 64-bit unsigned integer bounds.",
                offset=start_pos,
            )
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
    raise _ProtobufWireError(
        rule_id="MLA-ONNX-005",
        title="Overlong protobuf varint bomb in ONNX model",
        message=f"Varint starting at offset {start_pos} exceeded 10 continuation bytes.",
        offset=start_pos,
    )


def _iter_fields(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
) -> list[tuple[int, int, int, int, int]]:
    """Parse one protobuf message slice into (field_num, wire_type, val_or_start, val_end, tag_pos).

    For WIRE_VARINT, val_or_start holds the decoded integer value and val_end is 0.
    For WIRE_LEN, val_or_start..val_end are byte offsets into data.
    For WIRE_64BIT / WIRE_32BIT, val_or_start..val_end are the raw fixed byte bounds.
    """
    fields: list[tuple[int, int, int, int, int]] = []
    pos = start
    while pos < end:
        state.fields_parsed += 1
        if state.fields_parsed > state.policy.max_onnx_fields:
            raise _ProtobufWireError(
                rule_id="MLA-ONNX-007",
                title="ONNX protobuf field count limit exceeded",
                message=(
                    f"Model exceeded maximum {state.policy.max_onnx_fields} protobuf fields "
                    "(fail-closed DoS protection)."
                ),
                offset=pos,
            )
        tag_pos = pos
        tag, pos = _read_varint(data, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise _ProtobufWireError(
                rule_id="MLA-ONNX-005",
                title="Invalid protobuf field number 0 in ONNX model",
                message=f"Encountered illegal protobuf field number 0 at offset {tag_pos}.",
                offset=tag_pos,
            )

        if wire_type == WIRE_VARINT:
            value, pos = _read_varint(data, pos, end)
            fields.append((field_num, wire_type, value, 0, tag_pos))
        elif wire_type == WIRE_64BIT:
            if pos + 8 > end:
                raise _ProtobufWireError(
                    rule_id="MLA-ONNX-006",
                    title="Truncated 64-bit protobuf field in ONNX model",
                    message=f"64-bit field {field_num} at offset {tag_pos} overflows message end.",
                    offset=tag_pos,
                )
            fields.append((field_num, wire_type, pos, pos + 8, tag_pos))
            pos += 8
        elif wire_type == WIRE_LEN:
            length, pos = _read_varint(data, pos, end)
            if length > end - pos:
                raise _ProtobufWireError(
                    rule_id="MLA-ONNX-006",
                    title="Out-of-bounds length-delimited field in ONNX model",
                    message=(
                        f"Field {field_num} at offset {tag_pos} declares length {length}, "
                        f"exceeding remaining {end - pos} bytes."
                    ),
                    offset=tag_pos,
                )
            fields.append((field_num, wire_type, pos, pos + length, tag_pos))
            pos += length
        elif wire_type == WIRE_32BIT:
            if pos + 4 > end:
                raise _ProtobufWireError(
                    rule_id="MLA-ONNX-006",
                    title="Truncated 32-bit protobuf field in ONNX model",
                    message=f"32-bit field {field_num} at offset {tag_pos} overflows message end.",
                    offset=tag_pos,
                )
            fields.append((field_num, wire_type, pos, pos + 4, tag_pos))
            pos += 4
        else:
            raise _ProtobufWireError(
                rule_id="MLA-ONNX-005",
                title="Unsupported or malformed protobuf wire type in ONNX model",
                message=f"Field {field_num} at offset {tag_pos} has invalid wire type {wire_type}.",
                offset=tag_pos,
            )
    return fields


def _validate_external_location(
    tensor_name: str,
    location: str,
    offset: int,
    state: _WalkState,
) -> None:
    """Validate TensorProto external_data location against traversal and arbitrary read."""
    label = tensor_name or "<unnamed>"

    def report(rule_id: str, severity: Severity, title: str, message: str, cwe: str) -> None:
        state.findings.append(
            Finding(
                rule_id=rule_id,
                severity=severity,
                scanner=SCANNER_NAME,
                title=title,
                message=message,
                file_path=state.file_path,
                offset=offset,
                evidence=f"tensor={label!r}, location={location!r}",
                remediation=(
                    "Ensure ONNX external_data location values are relative filenames inside "
                    "the model directory with no parent traversal, absolute paths, or UNC paths."
                ),
                cwe=cwe,
            )
        )

    if not location or not location.strip():
        report(
            rule_id="MLA-ONNX-001",
            severity=Severity.HIGH,
            title="Empty ONNX external_data location",
            message=f"Tensor '{label}' specifies an empty external_data location.",
            cwe="CWE-20",
        )
        return

    if "\x00" in location:
        report(
            rule_id="MLA-ONNX-001",
            severity=Severity.CRITICAL,
            title="Null byte injection in ONNX external_data location",
            message=f"Tensor '{label}' external_data location contains embedded NUL byte(s).",
            cwe="CWE-158",
        )

    if location.startswith("\\\\") or location.startswith("//") or URI_SCHEME_RE.match(location):
        report(
            rule_id="MLA-ONNX-004",
            severity=Severity.CRITICAL,
            title="UNC share or URI scheme in ONNX external_data location",
            message=(
                f"Tensor '{label}' external_data location uses a UNC share or URI scheme "
                f"({location!r}), enabling SSRF or SMB credential leakage."
            ),
            cwe="CWE-22",
        )
        return

    if location.startswith("/") or location.startswith("\\") or WINDOWS_DRIVE_RE.match(location):
        report(
            rule_id="MLA-ONNX-003",
            severity=Severity.CRITICAL,
            title="Absolute filesystem path in ONNX external_data location",
            message=(
                f"Tensor '{label}' external_data location points to an absolute path "
                f"({location!r}), enabling arbitrary local file disclosure."
            ),
            cwe="CWE-22",
        )

    normalized = location.replace("\\", "/")
    segments = normalized.split("/")
    if ".." in segments or "%2e%2e" in location.lower():
        report(
            rule_id="MLA-ONNX-002",
            severity=Severity.CRITICAL,
            title="Directory traversal in ONNX external_data location",
            message=(
                f"Tensor '{label}' external_data location contains parent directory "
                f"traversal ({location!r}) (CVE-2024-27318 / CVE-2024-5187 class)."
            ),
            cwe="CWE-22",
        )


def _parse_string_string_entry(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    offset: int,
) -> tuple[str, str] | None:
    key = ""
    value = ""
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if wire_type == WIRE_LEN and field_num in (1, 2):
            try:
                decoded = data[a:b].decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                state.findings.append(
                    Finding(
                        rule_id="MLA-ONNX-008",
                        severity=Severity.HIGH,
                        scanner=SCANNER_NAME,
                        title="Invalid UTF-8 in ONNX external_data entry",
                        message="StringStringEntryProto contains non-UTF-8 bytes.",
                        file_path=state.file_path,
                        offset=offset,
                        cwe="CWE-20",
                    )
                )
                return None
            if field_num == 1:
                key = decoded
            else:
                value = decoded
    return key, value


def _walk_tensor(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=(
                f"Nested message depth exceeded policy cap {state.policy.max_onnx_depth} "
                "(possible cyclic or nested wire bomb)."
            ),
            offset=start,
        )

    tensor_name = ""
    data_location = 0
    ext_entries: list[tuple[str, str, int]] = []

    for field_num, wire_type, a, b, tag_pos in _iter_fields(data, start, end, state):
        if field_num == 8 and wire_type == WIRE_LEN:
            tensor_name = data[a:b].decode("utf-8", errors="replace")
        elif field_num == 14 and wire_type == WIRE_VARINT:
            data_location = a
        elif field_num == 13 and wire_type == WIRE_LEN:
            pair = _parse_string_string_entry(data, a, b, state, tag_pos)
            if pair is not None:
                ext_entries.append((pair[0], pair[1], tag_pos))

    saw_location = False
    for key, value, entry_offset in ext_entries:
        if key.lower() == "location":
            saw_location = True
            _validate_external_location(tensor_name, value, entry_offset, state)

    if data_location == 1 and not saw_location:
        state.findings.append(
            Finding(
                rule_id="MLA-ONNX-008",
                severity=Severity.HIGH,
                scanner=SCANNER_NAME,
                title="ONNX external tensor missing location entry",
                message=(
                    f"Tensor '{tensor_name or '<unnamed>'}' sets data_location=EXTERNAL (1) "
                    "without declaring an external_data 'location' key."
                ),
                file_path=state.file_path,
                offset=start,
                cwe="CWE-20",
            )
        )


def _walk_sparse_tensor(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=f"SparseTensorProto depth exceeded {state.policy.max_onnx_depth}.",
            offset=start,
        )
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if wire_type == WIRE_LEN and field_num in (1, 2):
            _walk_tensor(data, a, b, state, depth + 1)


def _walk_attribute(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=f"AttributeProto depth exceeded {state.policy.max_onnx_depth}.",
            offset=start,
        )
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if wire_type != WIRE_LEN:
            continue
        if field_num in (5, 10):  # t, tensors
            _walk_tensor(data, a, b, state, depth + 1)
        elif field_num in (6, 11):  # g, graphs (nested subgraphs)
            _walk_graph(data, a, b, state, depth + 1)
        elif field_num in (22, 23):  # sparse_tensor, sparse_tensors
            _walk_sparse_tensor(data, a, b, state, depth + 1)


def _walk_node(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=f"NodeProto depth exceeded {state.policy.max_onnx_depth}.",
            offset=start,
        )
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if field_num == 5 and wire_type == WIRE_LEN:  # attribute
            _walk_attribute(data, a, b, state, depth + 1)


def _walk_graph(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=f"GraphProto depth exceeded {state.policy.max_onnx_depth}.",
            offset=start,
        )
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if wire_type != WIRE_LEN:
            continue
        if field_num == 1:  # node
            _walk_node(data, a, b, state, depth + 1)
        elif field_num == 5:  # initializer
            _walk_tensor(data, a, b, state, depth + 1)
        elif field_num == 15:  # sparse_initializer
            _walk_sparse_tensor(data, a, b, state, depth + 1)


def _walk_function(
    data: bytes,
    start: int,
    end: int,
    state: _WalkState,
    depth: int,
) -> None:
    if depth > state.policy.max_onnx_depth:
        raise _ProtobufWireError(
            rule_id="MLA-ONNX-007",
            title="ONNX protobuf nesting depth exceeded",
            message=f"FunctionProto depth exceeded {state.policy.max_onnx_depth}.",
            offset=start,
        )
    for field_num, wire_type, a, b, _tag_pos in _iter_fields(data, start, end, state):
        if field_num == 5 and wire_type == WIRE_LEN:  # node
            _walk_node(data, a, b, state, depth + 1)


def scan_onnx_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
) -> list[Finding]:
    """Statically parse an ONNX protobuf model and validate external_data paths."""
    active_policy = policy or ScanPolicy()
    state = _WalkState(policy=active_policy, file_path=file_path, findings=[])

    if not data:
        state.findings.append(
            Finding(
                rule_id="MLA-ONNX-005",
                severity=Severity.CRITICAL,
                scanner=SCANNER_NAME,
                title="Empty ONNX file",
                message="ONNX artifact contains 0 bytes (fail-closed).",
                file_path=file_path,
                offset=0,
                cwe="CWE-20",
            )
        )
        return state.findings

    try:
        top_fields = _iter_fields(data, 0, len(data), state)
        for field_num, wire_type, a, b, _tag_pos in top_fields:
            if wire_type != WIRE_LEN:
                continue
            if field_num == 7:  # graph (GraphProto)
                _walk_graph(data, a, b, state, depth=1)
            elif field_num == 20:  # functions (FunctionProto)
                _walk_function(data, a, b, state, depth=1)
    except _ProtobufWireError as err:
        state.findings.append(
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

    return state.findings
