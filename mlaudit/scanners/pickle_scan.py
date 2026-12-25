"""Static fail-closed Python pickle opcode analyzer (protocols 0 through 5).

This scanner uses Python's pickletools.genops() opcode iterator paired with an
abstract stack and memo machine. It never executes deserialized code and never
imports the pickle module.
"""

from __future__ import annotations

import pickletools
import struct
from dataclasses import dataclass
from typing import Any

from mlaudit.models import Finding, ScanPolicy, Severity

SCANNER_NAME = "pickle"

# Root modules whose callables or attributes enable OS command execution,
# arbitrary code loading, network access, filesystem mutation, or sandbox escape.
CRITICAL_MODULES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "antigravity",
        "asyncio",
        "bdb",
        "cffi",
        "cgi",
        "cgitb",
        "cloudpickle",
        "code",
        "codeop",
        "commands",
        "compileall",
        "concurrent",
        "cPickle",
        "ctypes",
        "dill",
        "dis",
        "distutils",
        "doctest",
        "ensurepip",
        "fcntl",
        "fileinput",
        "ftplib",
        "gc",
        "getpass",
        "glob",
        "grp",
        "http",
        "httpx",
        "imp",
        "importlib",
        "inspect",
        "io",
        "joblib",
        "lib2to3",
        "linecache",
        "mailcap",
        "marshal",
        "mimetypes",
        "mmap",
        "modulefinder",
        "msvcrt",
        "multiprocessing",
        "netrc",
        "nt",
        "os",
        "pathlib",
        "pdb",
        "pickle",
        "_pickle",
        "pip",
        "pipes",
        "pkg_resources",
        "pkgutil",
        "platform",
        "plistlib",
        "popen2",
        "poplib",
        "posix",
        "profile",
        "cProfile",
        "pty",
        "pwd",
        "py_compile",
        "pydoc",
        "requests",
        "resource",
        "runpy",
        "setuptools",
        "shelve",
        "shlex",
        "shutil",
        "signal",
        "smtpd",
        "smtplib",
        "sndhdr",
        "socket",
        "socketserver",
        "spwd",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "sysconfig",
        "syslog",
        "tarfile",
        "telnetlib",
        "tempfile",
        "threading",
        "timeit",
        "tkinter",
        "tokenize",
        "trace",
        "tty",
        "turtle",
        "types",
        "unittest",
        "urllib",
        "urllib2",
        "urllib3",
        "uu",
        "venv",
        "webbrowser",
        "winreg",
        "winsound",
        "wsgiref",
        "xmlrpc",
        "zipfile",
        "zipimport",
    }
)

# Specific module.callable targets that are critical even when the root module
# contains benign helpers.
CRITICAL_CALLABLES: frozenset[str] = frozenset(
    {
        "__builtin__.__import__",
        "__builtin__.breakpoint",
        "__builtin__.compile",
        "__builtin__.delattr",
        "__builtin__.eval",
        "__builtin__.exec",
        "__builtin__.execfile",
        "__builtin__.getattr",
        "__builtin__.globals",
        "__builtin__.input",
        "__builtin__.locals",
        "__builtin__.open",
        "__builtin__.setattr",
        "__builtin__.type",
        "__builtin__.vars",
        "builtins.__import__",
        "builtins.breakpoint",
        "builtins.compile",
        "builtins.delattr",
        "builtins.eval",
        "builtins.exec",
        "builtins.getattr",
        "builtins.globals",
        "builtins.input",
        "builtins.locals",
        "builtins.open",
        "builtins.setattr",
        "builtins.type",
        "builtins.vars",
        "codecs.decode",
        "codecs.lookup",
        "codecs.open",
        "huggingface_hub.hf_hub_download",
        "keras.models.load_model",
        "numpy.f2py",
        "numpy.load",
        "numpy.testing._private.utils.runstringexamples",
        "operator.attrgetter",
        "operator.methodcaller",
        "tensorflow.keras.models.load_model",
        "torch.hub.load",
        "torch.hub.load_state_dict_from_url",
        "torch.jit.load",
        "torch.load",
        "torch.package.PackageImporter",
        "torch.serialization.load",
        "torch.storage._load_from_bytes",
        "torch.utils.model_zoo.load_url",
        "uuid._find_mac_near_keyword",
        "uuid._get_command_stdout",
        "uuid._popen",
        "yaml.full_load",
        "yaml.load",
        "yaml.unsafe_load",
    }
)

# Callables commonly chained into obfuscation or gadget pipelines.
HIGH_RISK_CALLABLES: frozenset[str] = frozenset(
    {
        "base64.a85decode",
        "base64.b16decode",
        "base64.b32decode",
        "base64.b64decode",
        "base64.b85decode",
        "functools.partial",
        "functools.reduce",
        "operator.itemgetter",
        "zlib.decompress",
        "bz2.decompress",
        "lzma.decompress",
        "gzip.decompress",
    }
)

# Known benign ML and standard-library constructors allowed with zero findings.
BENIGN_CALLABLES: frozenset[str] = frozenset(
    {
        "__builtin__.bool",
        "__builtin__.bytearray",
        "__builtin__.bytes",
        "__builtin__.complex",
        "__builtin__.dict",
        "__builtin__.float",
        "__builtin__.frozenset",
        "__builtin__.int",
        "__builtin__.list",
        "__builtin__.object",
        "__builtin__.range",
        "__builtin__.set",
        "__builtin__.slice",
        "__builtin__.str",
        "__builtin__.tuple",
        "_codecs.encode",
        "builtins.bool",
        "builtins.bytearray",
        "builtins.bytes",
        "builtins.complex",
        "builtins.dict",
        "builtins.float",
        "builtins.frozenset",
        "builtins.int",
        "builtins.list",
        "builtins.object",
        "builtins.range",
        "builtins.set",
        "builtins.slice",
        "builtins.str",
        "builtins.tuple",
        "collections.Counter",
        "collections.OrderedDict",
        "collections.defaultdict",
        "collections.deque",
        "copy_reg._reconstructor",
        "copyreg._reconstructor",
        "numpy._core.multiarray._reconstruct",
        "numpy._core.multiarray.scalar",
        "numpy.core.multiarray._reconstruct",
        "numpy.core.multiarray.scalar",
        "numpy.dtype",
        "numpy.ndarray",
        "torch.BFloat16Storage",
        "torch.BoolStorage",
        "torch.ByteStorage",
        "torch.CharStorage",
        "torch.ComplexDoubleStorage",
        "torch.ComplexFloatStorage",
        "torch.DoubleStorage",
        "torch.FloatStorage",
        "torch.HalfStorage",
        "torch.IntStorage",
        "torch.LongStorage",
        "torch.ShortStorage",
        "torch.Size",
        "torch.TypedStorage",
        "torch.UntypedStorage",
        "torch._utils._rebuild_device_tensor_from_numpy",
        "torch._utils._rebuild_parameter",
        "torch._utils._rebuild_parameter_with_state",
        "torch._utils._rebuild_qtensor",
        "torch._utils._rebuild_sparse_tensor",
        "torch._utils._rebuild_tensor",
        "torch._utils._rebuild_tensor_v2",
        "torch._utils._rebuild_tensor_v3",
    }
)

DANGEROUS_BUILD_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__class__",
        "__code__",
        "__dict__",
        "__getattr__",
        "__getattribute__",
        "__globals__",
        "__import__",
        "__init__",
        "__reduce__",
        "__reduce_ex__",
        "__setstate__",
        "__subclasses__",
    }
)


@dataclass(frozen=True)
class _Mark:
    """Stack sentinel pushed by MARK."""


@dataclass(frozen=True)
class _Literal:
    """Known static primitive pushed onto the abstract pickle stack."""

    value: Any


@dataclass(frozen=True)
class _GlobalRef:
    """Resolved module.name reference from GLOBAL or STACK_GLOBAL."""

    module: str
    name: str

    @property
    def fqname(self) -> str:
        return f"{self.module}.{self.name}"


@dataclass(frozen=True)
class _Container:
    """Static tuple, list, or dict built during abstract evaluation."""

    kind: str
    items: tuple[Any, ...]


@dataclass(frozen=True)
class _Dynamic:
    """Computed runtime value whose exact value is unknown statically."""

    origin: str


_MARK = _Mark()


def _truncate_evidence(text: str, limit: int = 160) -> str:
    cleaned = repr(text)
    if len(cleaned) > limit:
        return cleaned[: limit - 3] + "..."
    return cleaned


def _classify_global(
    module: str,
    name: str,
    policy: ScanPolicy,
) -> tuple[Severity | None, str, str]:
    """Return (severity, rule_id, reason) or (None, '', '') if benign."""
    fqname = f"{module}.{name}"
    if fqname in policy.allowed_pickle_globals:
        return None, "", ""
    if fqname in BENIGN_CALLABLES:
        return None, "", ""

    root_module = module.split(".", 1)[0]
    if fqname in CRITICAL_CALLABLES:
        return (
            Severity.CRITICAL,
            "MLA-PKL-001",
            f"Dangerous callable '{fqname}' allows arbitrary code execution or system access",
        )
    if root_module in CRITICAL_MODULES or module in CRITICAL_MODULES:
        return (
            Severity.CRITICAL,
            "MLA-PKL-001",
            f"Dangerous module reference '{fqname}' (root module '{root_module}')",
        )
    if fqname in HIGH_RISK_CALLABLES:
        return (
            Severity.HIGH,
            "MLA-PKL-002",
            f"High-risk gadget or decoder callable '{fqname}' commonly used in bypass chains",
        )
    if name.startswith("__") and name.endswith("__"):
        return (
            Severity.HIGH,
            "MLA-PKL-002",
            f"Suspicious dunder callable reference '{fqname}'",
        )

    if policy.strict:
        return (
            Severity.MEDIUM,
            "MLA-PKL-011",
            f"Unlisted third-party callable '{fqname}' (strict mode)",
        )
    return (
        Severity.LOW,
        "MLA-PKL-011",
        f"Unlisted callable '{fqname}' outside standard ML allowlist",
    )


def _extract_dict_keys(val: Any) -> list[str]:
    """Extract literal string keys from a dict container or 2-tuple BUILD state."""
    keys: list[str] = []
    if isinstance(val, _Container):
        if val.kind == "dict":
            for item in val.items:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], _Literal)
                    and isinstance(item[0].value, str)
                ):
                    keys.append(item[0].value)
        elif val.kind == "tuple":
            for part in val.items:
                keys.extend(_extract_dict_keys(part))
    return keys


def _pop_to_mark(stack: list[Any]) -> tuple[list[Any] | None, bool]:
    """Pop all elements back to the nearest _MARK. Returns (items, found)."""
    for idx in range(len(stack) - 1, -1, -1):
        if isinstance(stack[idx], _Mark):
            items = stack[idx + 1 :]
            del stack[idx:]
            return items, True
    return None, False


def _is_benign_pytorch_persid(val: Any) -> bool:
    """Recognize standard PyTorch ZIP persistent storage ID tuples."""
    if not isinstance(val, _Container) or val.kind != "tuple":
        return False
    if len(val.items) < 4:
        return False
    first = val.items[0]
    if not (isinstance(first, _Literal) and first.value == "storage"):
        return False
    second = val.items[1]
    return isinstance(second, _GlobalRef) and second.module == "torch"


def _scan_single_stream(
    data: bytes,
    stream_offset: int,
    file_path: str,
    member: str | None,
    policy: ScanPolicy,
    findings: list[Finding],
) -> tuple[bool, int]:
    """Scan one pickle stream starting at stream_offset.

    Returns (saw_stop, next_offset).
    """
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    op_count = 0
    saw_stop = False
    last_stop_end = len(data)
    slice_data = data[stream_offset:]

    def add_finding(
        rule_id: str,
        severity: Severity,
        title: str,
        message: str,
        offset: int | None,
        evidence: str | None = None,
        cwe: str = "CWE-502",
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
                    "Do not deserialize untrusted pickle files. Convert weights to "
                    "SafeTensors or verify artifact provenance before loading."
                ),
                cwe=cwe,
            )
        )

    def check_global(module: str, name: str, op_name: str, abs_pos: int) -> None:
        sev, rule_id, reason = _classify_global(module, name, policy)
        if sev is not None:
            add_finding(
                rule_id=rule_id,
                severity=sev,
                title=f"Unsafe pickle {op_name} reference",
                message=f"{reason} via opcode {op_name}.",
                offset=abs_pos,
                evidence=f"{op_name} {module}.{name}",
            )

    try:
        for opcode, arg, rel_pos in pickletools.genops(slice_data):
            op_count += 1
            abs_pos = stream_offset + (rel_pos if rel_pos is not None else 0)
            op = opcode.name

            if op_count > policy.max_pickle_ops:
                add_finding(
                    rule_id="MLA-PKL-008",
                    severity=Severity.HIGH,
                    title="Pickle opcode count limit exceeded",
                    message=(
                        f"Stream exceeded maximum allowed {policy.max_pickle_ops} opcodes "
                        "(fail-closed DoS protection)."
                    ),
                    offset=abs_pos,
                    cwe="CWE-400",
                )
                return False, len(data)

            if op == "PROTO":
                if not isinstance(arg, int) or arg < 0 or arg > 5:
                    add_finding(
                        rule_id="MLA-PKL-008",
                        severity=Severity.HIGH,
                        title="Unsupported pickle protocol version",
                        message=f"Pickle declared unsupported protocol version: {arg!r}.",
                        offset=abs_pos,
                    )
            elif op == "FRAME":
                if isinstance(arg, int) and (abs_pos + 9 + arg > len(data)):
                    add_finding(
                        rule_id="MLA-PKL-008",
                        severity=Severity.CRITICAL,
                        title="Truncated pickle FRAME length",
                        message=(
                            f"FRAME declares {arg} bytes at offset {abs_pos}, "
                            "exceeding remaining payload length."
                        ),
                        offset=abs_pos,
                    )
            elif op == "MARK":
                stack.append(_MARK)
            elif op in (
                "NONE",
                "NEWTRUE",
                "NEWFALSE",
                "INT",
                "BININT",
                "BININT1",
                "BININT2",
                "LONG",
                "LONG1",
                "LONG4",
                "FLOAT",
                "BINFLOAT",
                "STRING",
                "BINSTRING",
                "SHORT_BINSTRING",
                "UNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE",
                "BINUNICODE8",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
                "BYTEARRAY8",
            ):
                stack.append(_Literal(arg))
            elif op == "EMPTY_TUPLE":
                stack.append(_Container("tuple", ()))
            elif op == "EMPTY_LIST":
                stack.append(_Container("list", ()))
            elif op == "EMPTY_DICT":
                stack.append(_Container("dict", ()))
            elif op == "EMPTY_SET":
                stack.append(_Container("set", ()))
            elif op == "TUPLE1":
                if len(stack) < 1:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "TUPLE1 encountered with empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(_Container("tuple", (stack.pop(),)))
            elif op == "TUPLE2":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "TUPLE2 encountered with fewer than 2 items.",
                        abs_pos,
                    )
                    return False, len(data)
                b_val = stack.pop()
                a_val = stack.pop()
                stack.append(_Container("tuple", (a_val, b_val)))
            elif op == "TUPLE3":
                if len(stack) < 3:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "TUPLE3 encountered with fewer than 3 items.",
                        abs_pos,
                    )
                    return False, len(data)
                c_val = stack.pop()
                b_val = stack.pop()
                a_val = stack.pop()
                stack.append(_Container("tuple", (a_val, b_val, c_val)))
            elif op == "TUPLE":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle missing MARK",
                        "TUPLE encountered without matching MARK.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(_Container("tuple", tuple(items)))
            elif op == "LIST":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle missing MARK",
                        "LIST encountered without matching MARK.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(_Container("list", tuple(items)))
            elif op == "FROZENSET":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle missing MARK",
                        "FROZENSET encountered without matching MARK.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(_Container("frozenset", tuple(items)))
            elif op == "DICT":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None or len(items) % 2 != 0:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle DICT opcode",
                        "DICT encountered without matching MARK or even key/value count.",
                        abs_pos,
                    )
                    return False, len(data)
                pairs = tuple((items[i], items[i + 1]) for i in range(0, len(items), 2))
                stack.append(_Container("dict", pairs))
            elif op == "APPEND":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "APPEND encountered with fewer than 2 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                val = stack.pop()
                target = stack[-1]
                if isinstance(target, _Container) and target.kind == "list":
                    stack[-1] = _Container("list", (*target.items, val))
            elif op == "APPENDS":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None or not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle APPENDS opcode",
                        "APPENDS encountered without matching MARK or target list.",
                        abs_pos,
                    )
                    return False, len(data)
                target = stack[-1]
                if isinstance(target, _Container) and target.kind == "list":
                    stack[-1] = _Container("list", (*target.items, *items))
            elif op == "ADDITEMS":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None or not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle ADDITEMS opcode",
                        "ADDITEMS encountered without matching MARK or target set.",
                        abs_pos,
                    )
                    return False, len(data)
                target = stack[-1]
                if isinstance(target, _Container) and target.kind == "set":
                    stack[-1] = _Container("set", (*target.items, *items))
            elif op == "SETITEM":
                if len(stack) < 3:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "SETITEM encountered with fewer than 3 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                val = stack.pop()
                key = stack.pop()
                target = stack[-1]
                if isinstance(target, _Container) and target.kind == "dict":
                    stack[-1] = _Container("dict", (*target.items, (key, val)))
            elif op == "SETITEMS":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None or not stack or len(items) % 2 != 0:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle SETITEMS opcode",
                        "SETITEMS encountered without valid MARK, pairs, or target dict.",
                        abs_pos,
                    )
                    return False, len(data)
                target = stack[-1]
                if isinstance(target, _Container) and target.kind == "dict":
                    pairs = tuple((items[i], items[i + 1]) for i in range(0, len(items), 2))
                    stack[-1] = _Container("dict", (*target.items, *pairs))
            elif op == "POP":
                if not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "POP encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.pop()
            elif op == "POP_MARK":
                _, ok = _pop_to_mark(stack)
                if not ok:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle missing MARK",
                        "POP_MARK encountered without matching MARK.",
                        abs_pos,
                    )
                    return False, len(data)
            elif op == "DUP":
                if not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "DUP encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(stack[-1])
            elif op in ("PUT", "BINPUT", "LONG_BINPUT"):
                if not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        f"{op} encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                if isinstance(arg, int):
                    memo[arg] = stack[-1]
            elif op == "MEMOIZE":
                if not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle stack underflow",
                        "MEMOIZE encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                memo[len(memo)] = stack[-1]
            elif op in ("GET", "BINGET", "LONG_BINGET"):
                if not isinstance(arg, int) or arg not in memo:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle memo lookup",
                        f"{op} references undefined memo slot {arg!r}.",
                        abs_pos,
                    )
                    return False, len(data)
                stack.append(memo[arg])
            elif op == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle GLOBAL argument",
                        f"GLOBAL opcode has invalid module/name pair: {arg!r}.",
                        abs_pos,
                    )
                    return False, len(data)
                module, name = arg.split(" ", 1)
                check_global(module, name, "GLOBAL", abs_pos)
                stack.append(_GlobalRef(module, name))
            elif op == "STACK_GLOBAL":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle STACK_GLOBAL underflow",
                        "STACK_GLOBAL encountered with fewer than 2 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                name_obj = stack.pop()
                mod_obj = stack.pop()
                if (
                    isinstance(mod_obj, _Literal)
                    and isinstance(mod_obj.value, str)
                    and isinstance(name_obj, _Literal)
                    and isinstance(name_obj.value, str)
                ):
                    check_global(mod_obj.value, name_obj.value, "STACK_GLOBAL", abs_pos)
                    stack.append(_GlobalRef(mod_obj.value, name_obj.value))
                else:
                    add_finding(
                        rule_id="MLA-PKL-003",
                        severity=Severity.CRITICAL,
                        title="Obfuscated or dynamic STACK_GLOBAL bypass",
                        message=(
                            "STACK_GLOBAL received non-literal or dynamically constructed "
                            "module/callable arguments, indicating a static-scanner bypass attempt."
                        ),
                        offset=abs_pos,
                        evidence=f"module={mod_obj!r}, name={name_obj!r}",
                    )
                    stack.append(_Dynamic("obfuscated_stack_global"))
            elif op == "INST":
                items, ok = _pop_to_mark(stack)
                if not ok or items is None or not isinstance(arg, str) or " " not in arg:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle INST opcode",
                        f"INST opcode malformed or missing MARK (arg={arg!r}).",
                        abs_pos,
                    )
                    return False, len(data)
                module, name = arg.split(" ", 1)
                check_global(module, name, "INST", abs_pos)
                stack.append(_Dynamic(f"INST:{module}.{name}"))
            elif op == "OBJ":
                items, ok = _pop_to_mark(stack)
                if not ok or not items:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle OBJ opcode",
                        "OBJ encountered without matching MARK or callable.",
                        abs_pos,
                    )
                    return False, len(data)
                cls_obj = items[0]
                if isinstance(cls_obj, _GlobalRef):
                    stack.append(_Dynamic(f"OBJ:{cls_obj.fqname}"))
                else:
                    add_finding(
                        rule_id="MLA-PKL-004",
                        severity=Severity.CRITICAL,
                        title="Dynamic callable instantiation via OBJ",
                        message=(
                            "OBJ invokes a non-literal or dynamically computed class/callable."
                        ),
                        offset=abs_pos,
                        evidence=f"OBJ({cls_obj!r})",
                    )
                    stack.append(_Dynamic("OBJ:dynamic"))
            elif op == "NEWOBJ":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle NEWOBJ underflow",
                        "NEWOBJ encountered with fewer than 2 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                _args = stack.pop()
                cls_obj = stack.pop()
                if isinstance(cls_obj, _GlobalRef):
                    stack.append(_Dynamic(f"NEWOBJ:{cls_obj.fqname}"))
                else:
                    add_finding(
                        rule_id="MLA-PKL-004",
                        severity=Severity.CRITICAL,
                        title="Dynamic callable instantiation via NEWOBJ",
                        message="NEWOBJ invokes a dynamically constructed class object.",
                        offset=abs_pos,
                        evidence=f"NEWOBJ({cls_obj!r})",
                    )
                    stack.append(_Dynamic("NEWOBJ:dynamic"))
            elif op == "NEWOBJ_EX":
                if len(stack) < 3:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle NEWOBJ_EX underflow",
                        "NEWOBJ_EX encountered with fewer than 3 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                _kwargs = stack.pop()
                _args = stack.pop()
                cls_obj = stack.pop()
                if isinstance(cls_obj, _GlobalRef):
                    stack.append(_Dynamic(f"NEWOBJ_EX:{cls_obj.fqname}"))
                else:
                    add_finding(
                        rule_id="MLA-PKL-004",
                        severity=Severity.CRITICAL,
                        title="Dynamic callable instantiation via NEWOBJ_EX",
                        message="NEWOBJ_EX invokes a dynamically constructed class object.",
                        offset=abs_pos,
                        evidence=f"NEWOBJ_EX({cls_obj!r})",
                    )
                    stack.append(_Dynamic("NEWOBJ_EX:dynamic"))
            elif op == "REDUCE":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle REDUCE underflow",
                        "REDUCE encountered with fewer than 2 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                _args = stack.pop()
                fn_obj = stack.pop()
                if isinstance(fn_obj, _GlobalRef):
                    stack.append(_Dynamic(f"REDUCE:{fn_obj.fqname}"))
                else:
                    add_finding(
                        rule_id="MLA-PKL-004",
                        severity=Severity.CRITICAL,
                        title="Chained dynamic callable execution via REDUCE",
                        message=(
                            "REDUCE invokes a dynamically returned callable (for example from "
                            "operator.attrgetter, builtins.getattr, or a nested REDUCE chain)."
                        ),
                        offset=abs_pos,
                        evidence=f"REDUCE({fn_obj!r})",
                    )
                    stack.append(_Dynamic("REDUCE:dynamic"))
            elif op == "BUILD":
                if len(stack) < 2:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle BUILD underflow",
                        "BUILD encountered with fewer than 2 stack items.",
                        abs_pos,
                    )
                    return False, len(data)
                state = stack.pop()
                inst = stack[-1]
                if isinstance(inst, _GlobalRef):
                    add_finding(
                        rule_id="MLA-PKL-006",
                        severity=Severity.CRITICAL,
                        title="Attribute mutation via BUILD on imported global",
                        message=(
                            f"BUILD mutates attributes directly on imported global "
                            f"'{inst.fqname}', a known pickle sandbox-escape technique."
                        ),
                        offset=abs_pos,
                        evidence=f"BUILD on {inst.fqname}",
                    )
                dict_keys = _extract_dict_keys(state)
                dangerous_keys = sorted(set(dict_keys) & DANGEROUS_BUILD_ATTRS)
                if dangerous_keys:
                    add_finding(
                        rule_id="MLA-PKL-006",
                        severity=Severity.CRITICAL,
                        title="Dangerous dunder attribute injection via BUILD",
                        message=(
                            f"BUILD attempts to assign sensitive attributes: "
                            f"{', '.join(dangerous_keys)}."
                        ),
                        offset=abs_pos,
                        evidence=f"BUILD keys={dangerous_keys}",
                    )
            elif op in ("EXT1", "EXT2", "EXT4"):
                add_finding(
                    rule_id="MLA-PKL-007",
                    severity=Severity.HIGH,
                    title="Dynamic copyreg extension opcode",
                    message=(
                        f"{op} resolves an external copyreg extension code ({arg!r}) "
                        "whose target cannot be verified statically."
                    ),
                    offset=abs_pos,
                    evidence=f"{op} {arg!r}",
                )
                stack.append(_Dynamic(f"{op}:{arg!r}"))
            elif op == "PERSID":
                if isinstance(arg, str) and (".." in arg or arg.startswith("/") or "\x00" in arg):
                    add_finding(
                        rule_id="MLA-PKL-005",
                        severity=Severity.HIGH,
                        title="Suspicious persistent ID reference",
                        message=f"PERSID contains path-like or null-byte content: {arg!r}.",
                        offset=abs_pos,
                        evidence=_truncate_evidence(str(arg)),
                        cwe="CWE-22",
                    )
                elif policy.strict:
                    add_finding(
                        rule_id="MLA-PKL-005",
                        severity=Severity.MEDIUM,
                        title="Persistent ID opcode in strict mode",
                        message=f"PERSID delegates object loading to persistent_load({arg!r}).",
                        offset=abs_pos,
                        evidence=_truncate_evidence(str(arg)),
                    )
                stack.append(_Dynamic("PERSID"))
            elif op == "BINPERSID":
                if not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle BINPERSID underflow",
                        "BINPERSID encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
                pid = stack.pop()
                if not _is_benign_pytorch_persid(pid) and policy.strict:
                    add_finding(
                        rule_id="MLA-PKL-005",
                        severity=Severity.MEDIUM,
                        title="Non-standard BINPERSID reference in strict mode",
                        message=(
                            "BINPERSID delegates object creation to persistent_load with a "
                            "non-standard payload."
                        ),
                        offset=abs_pos,
                        evidence=_truncate_evidence(repr(pid)),
                    )
                stack.append(_Dynamic("BINPERSID"))
            elif op in ("NEXT_BUFFER", "READONLY_BUFFER"):
                if op == "NEXT_BUFFER":
                    stack.append(_Dynamic("NEXT_BUFFER"))
                elif not stack:
                    add_finding(
                        "MLA-PKL-008",
                        Severity.CRITICAL,
                        "Malformed pickle READONLY_BUFFER underflow",
                        "READONLY_BUFFER encountered on empty stack.",
                        abs_pos,
                    )
                    return False, len(data)
            elif op == "STOP":
                saw_stop = True
                last_stop_end = abs_pos + 1
                break

            if len(stack) > policy.max_pickle_stack_depth:
                add_finding(
                    rule_id="MLA-PKL-008",
                    severity=Severity.HIGH,
                    title="Pickle stack depth limit exceeded",
                    message=(
                        f"Abstract stack depth exceeded {policy.max_pickle_stack_depth} items "
                        "(fail-closed DoS protection)."
                    ),
                    offset=abs_pos,
                    cwe="CWE-400",
                )
                return False, len(data)
    except (ValueError, EOFError, IndexError, UnicodeDecodeError, struct.error) as exc:
        err_text = str(exc)
        if "before seeing STOP" in err_text:
            add_finding(
                rule_id="MLA-PKL-009",
                severity=Severity.HIGH,
                title="Truncated pickle stream missing STOP opcode",
                message=f"Pickle opcode stream ended without a terminating STOP opcode: {err_text}",
                offset=len(data),
            )
        else:
            add_finding(
                rule_id="MLA-PKL-008",
                severity=Severity.CRITICAL,
                title="Malformed or truncated pickle opcode stream",
                message=f"Static pickletools parser failed closed: {err_text}",
                offset=stream_offset,
            )
        return False, len(data)

    if not saw_stop:
        add_finding(
            rule_id="MLA-PKL-009",
            severity=Severity.HIGH,
            title="Truncated pickle stream missing STOP opcode",
            message="Pickle opcode stream ended without a terminating STOP (0x2e) opcode.",
            offset=len(data),
        )
        return False, len(data)

    return True, last_stop_end


def scan_pickle_bytes(
    data: bytes,
    file_path: str,
    policy: ScanPolicy | None = None,
    member: str | None = None,
) -> list[Finding]:
    """Statically scan raw pickle bytes across protocols 0 through 5."""
    active_policy = policy or ScanPolicy()
    findings: list[Finding] = []

    if not data:
        findings.append(
            Finding(
                rule_id="MLA-PKL-008",
                severity=Severity.HIGH,
                scanner=SCANNER_NAME,
                title="Empty pickle byte stream",
                message="Pickle artifact contains 0 bytes (fail-closed).",
                file_path=file_path,
                offset=0,
                member=member,
                cwe="CWE-502",
            )
        )
        return findings

    offset = 0
    stream_index = 0
    while offset < len(data):
        stream_index += 1
        if stream_index > active_policy.max_pickle_streams:
            findings.append(
                Finding(
                    rule_id="MLA-PKL-010",
                    severity=Severity.HIGH,
                    scanner=SCANNER_NAME,
                    title="Excessive concatenated pickle streams",
                    message=(
                        f"Exceeded maximum {active_policy.max_pickle_streams} concatenated "
                        "pickle streams."
                    ),
                    file_path=file_path,
                    offset=offset,
                    member=member,
                    cwe="CWE-400",
                )
            )
            break

        saw_stop, next_offset = _scan_single_stream(
            data=data,
            stream_offset=offset,
            file_path=file_path,
            member=member,
            policy=active_policy,
            findings=findings,
        )
        if not saw_stop or next_offset <= offset:
            break
        if next_offset < len(data):
            trailing_len = len(data) - next_offset
            findings.append(
                Finding(
                    rule_id="MLA-PKL-010",
                    severity=Severity.HIGH,
                    scanner=SCANNER_NAME,
                    title="Trailing data or concatenated stream after pickle STOP",
                    message=(
                        f"Found {trailing_len} trailing bytes after pickle STOP at offset "
                        f"{next_offset}; continuing static inspection for smuggled payloads."
                    ),
                    file_path=file_path,
                    offset=next_offset,
                    member=member,
                    cwe="CWE-502",
                )
            )
            offset = next_offset
        else:
            break

    return findings
