"""Static fail-closed scanner for PyTorch ZIP model archives (.pt/.pth/.bin/.ckpt)."""

from __future__ import annotations

import io
import re
import struct
import zipfile
import zlib

from mlaudit.models import Finding, ScanPolicy, Severity
from mlaudit.scanners.pickle_scan import scan_pickle_bytes

SCANNER_NAME = "pytorch_zip"

EOCD_SIGNATURE = b"PK\x05\x06"
ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"

WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

PICKLE_ENTRY_BASENAMES: frozenset[str] = frozenset(
    {
        "data.pkl",
        "constants.pkl",
        "bytecode.pkl",
    }
)

EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".bat",
        ".cmd",
        ".dll",
        ".dylib",
        ".exe",
        ".ps1",
        ".sh",
        ".so",
    }
)

TRAILING_POLYGLOT_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "embedded ZIP archive"),
    (b"\x7fELF", "ELF binary"),
    (b"MZ", "PE executable"),
    (b"#!", "script shebang"),
    (b"\x80\x02", "Python pickle protocol 2"),
    (b"\x80\x03", "Python pickle protocol 3"),
    (b"\x80\x04", "Python pickle protocol 4"),
    (b"\x80\x05", "Python pickle protocol 5"),
)


def _find_eocd_end(data: bytes) -> int | None:
    """Locate the exact logical byte end of the ZIP End of Central Directory record."""
    search_end = len(data)
    while True:
        pos = data.rfind(EOCD_SIGNATURE, 0, search_end)
        if pos == -1:
            return None
        if pos + 22 <= len(data):
            cd_size, cd_offset, comment_len = struct.unpack("<IIH", data[pos + 12 : pos + 22])
            zip_end = int(pos + 22 + comment_len)
            if zip_end <= len(data):
                # Standard ZIP check: CD immediately precedes EOCD, or ZIP64 locator precedes EOCD
                if cd_offset + cd_size == pos:
                    return zip_end
                if (
                    (cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF)
                    and pos >= 20
                    and data[pos - 20 : pos - 16] == ZIP64_LOCATOR_SIGNATURE
                ):
                    return zip_end
                # Also accept archives with prepended bytes where CD ends before EOCD
                if cd_offset + cd_size <= pos and cd_size > 0:
                    return zip_end
        search_end = pos


def _detect_trailing_signature(trailing: bytes) -> str | None:
    stripped = trailing.lstrip(b"\x00 \t\r\n")
    for sig, label in TRAILING_POLYGLOT_SIGNATURES:
        if trailing.startswith(sig) or stripped.startswith(sig):
            return label
    return None


def _is_zip_slip_path(name: str) -> str | None:
    """Return a human-readable violation reason if archive member path is unsafe."""
    if "\x00" in name:
        return "embedded NUL byte"
    if name.startswith("/") or name.startswith("\\") or WINDOWS_DRIVE_RE.match(name):
        return "absolute filesystem path"
    if name.startswith("\\\\") or name.startswith("//"):
        return "UNC network path"
    normalized = name.replace("\\", "/")
    segments = normalized.split("/")
    if ".." in segments:
        return "parent directory traversal ('..')"
    return None


def _is_pickle_member(name: str) -> bool:
    lower = name.replace("\\", "/").lower()
    basename = lower.rsplit("/", 1)[-1]
    return basename in PICKLE_ENTRY_BASENAMES or lower.endswith((".pkl", ".pickle"))


def _read_bounded_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    """Decompress a ZIP member with a strict upper bound to defeat spoofed header sizes."""
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OverflowError(
                    f"Decompressed bytes for '{info.filename}' exceeded safety cap ({max_bytes})"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def scan_pytorch_zip_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
) -> list[Finding]:
    """Scan a PyTorch ZIP archive for Zip Slip, zip bombs, polyglots, and poisoned pickles."""
    active_policy = policy or ScanPolicy()
    findings: list[Finding] = []

    def add_finding(
        rule_id: str,
        severity: Severity,
        title: str,
        message: str,
        offset: int | None = None,
        member: str | None = None,
        evidence: str | None = None,
        cwe: str = "CWE-22",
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
                member=member,
                evidence=evidence,
                remediation=(
                    "Do not extract or load untrusted PyTorch ZIP checkpoints. Convert trusted "
                    "weights to SafeTensors and validate archive integrity."
                ),
                cwe=cwe,
            )
        )

    if len(data) < 22:
        add_finding(
            rule_id="MLA-ZIP-001",
            severity=Severity.CRITICAL,
            title="Truncated ZIP archive",
            message=f"Archive is {len(data)} bytes (minimum valid ZIP is 22 bytes).",
            offset=0,
            cwe="CWE-20",
        )
        return findings

    # Check for prepended polyglot bytes before first local ZIP header
    if not data.startswith(LOCAL_HEADER_SIGNATURE) and not data.startswith(EOCD_SIGNATURE):
        first_pk = data.find(LOCAL_HEADER_SIGNATURE)
        add_finding(
            rule_id="MLA-ZIP-009",
            severity=Severity.HIGH,
            title="Prepended polyglot bytes before ZIP archive header",
            message=(
                f"Archive does not start with ZIP magic bytes (first local header at offset "
                f"{first_pk if first_pk >= 0 else 'not found'})."
            ),
            offset=0,
            cwe="CWE-434",
        )

    # Check for trailing polyglot bytes after EOCD
    eocd_end = _find_eocd_end(data)
    if eocd_end is not None and eocd_end < len(data):
        trailing = data[eocd_end:]
        sig_label = _detect_trailing_signature(trailing)
        severity = Severity.CRITICAL if sig_label else Severity.HIGH
        detail = (
            f" Trailing bytes match {sig_label}."
            if sig_label
            else " Unreferenced trailing bytes may hide a polyglot payload."
        )
        add_finding(
            rule_id="MLA-ZIP-007",
            severity=severity,
            title="Trailing polyglot bytes after ZIP End of Central Directory",
            message=(f"Found {len(trailing)} bytes after ZIP EOCD at offset {eocd_end}.{detail}"),
            offset=eocd_end,
            evidence=f"trailing_bytes={len(trailing)}",
            cwe="CWE-434",
        )

    zip_payload = data[:eocd_end] if (eocd_end is not None and eocd_end < len(data)) else data

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_payload), mode="r")
    except (
        zipfile.BadZipFile,
        struct.error,
        zlib.error,
        RuntimeError,
        EOFError,
        ValueError,
    ) as exc:
        add_finding(
            rule_id="MLA-ZIP-001",
            severity=Severity.CRITICAL,
            title="Corrupted or malformed ZIP archive",
            message=f"ZIP central directory parsing failed closed: {exc}",
            offset=0,
            cwe="CWE-20",
        )
        return findings

    with zf:
        infos = zf.infolist()
        if len(infos) > active_policy.max_zip_entries:
            add_finding(
                rule_id="MLA-ZIP-002",
                severity=Severity.CRITICAL,
                title="ZIP archive entry count exceeds safety cap",
                message=(
                    f"Archive contains {len(infos)} entries, exceeding policy cap "
                    f"{active_policy.max_zip_entries} (potential zip-bomb DoS)."
                ),
                offset=0,
                evidence=f"entries={len(infos)}",
                cwe="CWE-409",
            )
            return findings

        seen_names: set[str] = set()
        total_uncompressed = 0

        for info in infos:
            name = info.filename
            if name in seen_names:
                add_finding(
                    rule_id="MLA-ZIP-003",
                    severity=Severity.HIGH,
                    title="Duplicate member filename in ZIP central directory",
                    message=(
                        f"Archive contains duplicate entry '{name}', creating parser-differential "
                        "shadowing risk between scanners and loaders."
                    ),
                    offset=info.header_offset,
                    member=name,
                    evidence=f"duplicate={name}",
                    cwe="CWE-436",
                )
            seen_names.add(name)

            # Zip Slip validation
            slip_reason = _is_zip_slip_path(name)
            if slip_reason is not None:
                add_finding(
                    rule_id="MLA-ZIP-004",
                    severity=Severity.CRITICAL,
                    title="Zip Slip path traversal entry detected",
                    message=f"Archive member '{name}' is unsafe: {slip_reason}.",
                    offset=info.header_offset,
                    member=name,
                    evidence=f"filename={name!r}",
                    cwe="CWE-22",
                )

            # Symlink detection (Unix mode bits in upper 16 bits of external_attr)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                add_finding(
                    rule_id="MLA-ZIP-005",
                    severity=Severity.HIGH,
                    title="Symlink member inside model ZIP archive",
                    message=f"Archive member '{name}' is a POSIX symbolic link.",
                    offset=info.header_offset,
                    member=name,
                    cwe="CWE-59",
                )

            # Unexpected binary executable or shell script inside model archive
            lower_name = name.lower()
            for ext in EXECUTABLE_EXTENSIONS:
                if lower_name.endswith(ext):
                    add_finding(
                        rule_id="MLA-ZIP-008",
                        severity=Severity.HIGH,
                        title="Executable or script artifact inside model archive",
                        message=f"Archive contains unexpected executable/script entry '{name}'.",
                        offset=info.header_offset,
                        member=name,
                        evidence=f"extension={ext}",
                        cwe="CWE-434",
                    )
                    break

            # Zip bomb checks before decompression
            total_uncompressed += info.file_size
            is_bomb = False
            if (
                info.file_size > active_policy.max_zip_uncompressed_bytes
                or total_uncompressed > active_policy.max_zip_uncompressed_bytes
            ):
                is_bomb = True
                add_finding(
                    rule_id="MLA-ZIP-006",
                    severity=Severity.CRITICAL,
                    title="Zip bomb detected: unpacked size exceeds safety cap",
                    message=(
                        f"Member '{name}' declares {info.file_size} bytes "
                        f"(cumulative {total_uncompressed} bytes), exceeding cap "
                        f"{active_policy.max_zip_uncompressed_bytes} bytes."
                    ),
                    offset=info.header_offset,
                    member=name,
                    evidence=f"file_size={info.file_size}, total={total_uncompressed}",
                    cwe="CWE-409",
                )
            elif info.file_size >= 65_536:
                if info.compress_size == 0:
                    is_bomb = True
                    add_finding(
                        rule_id="MLA-ZIP-006",
                        severity=Severity.CRITICAL,
                        title="Zip bomb detected: zero compressed size for non-empty member",
                        message=(
                            f"Member '{name}' declares {info.file_size} uncompressed bytes "
                            "with 0 compressed bytes."
                        ),
                        offset=info.header_offset,
                        member=name,
                        cwe="CWE-409",
                    )
                else:
                    ratio = info.file_size / info.compress_size
                    if ratio > active_policy.max_zip_compression_ratio:
                        is_bomb = True
                        add_finding(
                            rule_id="MLA-ZIP-006",
                            severity=Severity.CRITICAL,
                            title="Zip bomb detected: excessive compression ratio",
                            message=(
                                f"Member '{name}' has compression ratio {ratio:.1f}x "
                                f"({info.file_size} / {info.compress_size} bytes), exceeding "
                                f"policy cap {active_policy.max_zip_compression_ratio:.1f}x."
                            ),
                            offset=info.header_offset,
                            member=name,
                            evidence=f"ratio={ratio:.1f}x",
                            cwe="CWE-409",
                        )

            # Forward embedded pickle entries to static pickle scanner
            if not is_bomb and not info.is_dir() and _is_pickle_member(name):
                cap = min(
                    active_policy.max_file_size_bytes,
                    active_policy.max_zip_uncompressed_bytes,
                )
                try:
                    pkl_bytes = _read_bounded_member(zf, info, max_bytes=cap)
                except OverflowError as exc:
                    add_finding(
                        rule_id="MLA-ZIP-006",
                        severity=Severity.CRITICAL,
                        title="Zip bomb detected during bounded decompression",
                        message=str(exc),
                        offset=info.header_offset,
                        member=name,
                        cwe="CWE-409",
                    )
                    continue
                except (
                    zipfile.BadZipFile,
                    zlib.error,
                    RuntimeError,
                    EOFError,
                    ValueError,
                ) as exc:
                    add_finding(
                        rule_id="MLA-ZIP-001",
                        severity=Severity.CRITICAL,
                        title="Corrupted embedded pickle member in ZIP archive",
                        message=f"Failed to decompress '{name}': {exc}",
                        offset=info.header_offset,
                        member=name,
                        cwe="CWE-20",
                    )
                    continue

                if info.compress_size > 0 and len(pkl_bytes) >= 65_536:
                    actual_ratio = len(pkl_bytes) / info.compress_size
                    if actual_ratio > active_policy.max_zip_compression_ratio:
                        add_finding(
                            rule_id="MLA-ZIP-006",
                            severity=Severity.CRITICAL,
                            title="Spoofed ZIP header / actual compression ratio exceeds cap",
                            message=(
                                f"Actual decompressed size of '{name}' ({len(pkl_bytes)} bytes) "
                                f"yields {actual_ratio:.1f}x compression ratio."
                            ),
                            offset=info.header_offset,
                            member=name,
                            cwe="CWE-409",
                        )
                        continue

                pkl_findings = scan_pickle_bytes(
                    data=pkl_bytes,
                    file_path=file_path,
                    policy=active_policy,
                    member=name,
                )
                findings.extend(pkl_findings)

    return findings
