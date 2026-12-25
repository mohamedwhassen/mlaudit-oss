"""Self-contained synthetic fixture builders for mlaudit demo and benchmarks.

All binary model fixtures are constructed directly from wire primitives using
only the Python standard library (zero pickle deserialization, zero ML runtime).
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Protobuf wire helpers (for ONNX fixtures)
# ---------------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    """Encode a non-negative integer as a protobuf unsigned base-128 varint."""
    if value < 0:
        raise ValueError("varint value must be non-negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def encode_pb_varint_field(field_num: int, value: int) -> bytes:
    return encode_varint((field_num << 3) | 0) + encode_varint(value)


def encode_pb_len_field(field_num: int, payload: bytes) -> bytes:
    return encode_varint((field_num << 3) | 2) + encode_varint(len(payload)) + payload


def encode_pb_string_entry(key: str, value: str) -> bytes:
    return encode_pb_len_field(1, key.encode("utf-8")) + encode_pb_len_field(
        2, value.encode("utf-8")
    )


def build_onnx_model_bytes(
    external_locations: list[tuple[str, str]],
    include_inline_tensors: int = 0,
) -> bytes:
    """Build a minimal valid ONNX ModelProto with TensorProto initializers."""
    graph_parts: list[bytes] = [encode_pb_len_field(2, b"main_graph")]

    for tensor_name, location in external_locations:
        ext_entry = encode_pb_string_entry("location", location)
        tensor = (
            encode_pb_varint_field(2, 1)  # data_type = FLOAT
            + encode_pb_len_field(8, tensor_name.encode("utf-8"))
            + encode_pb_len_field(13, ext_entry)
            + encode_pb_varint_field(14, 1)  # data_location = EXTERNAL
        )
        graph_parts.append(encode_pb_len_field(5, tensor))

    for idx in range(include_inline_tensors):
        tensor = (
            encode_pb_varint_field(2, 1)
            + encode_pb_len_field(8, f"layer_{idx}.weight".encode())
            + encode_pb_len_field(9, b"\x00\x00\x80\x3f" * 16)
        )
        graph_parts.append(encode_pb_len_field(5, tensor))

    graph_bytes = b"".join(graph_parts)
    return (
        encode_pb_varint_field(1, 9)  # ir_version = 9
        + encode_pb_len_field(2, b"mlaudit-fixture")
        + encode_pb_len_field(7, graph_bytes)
    )


# ---------------------------------------------------------------------------
# Pickle bytecode builders (pure opcode bytes, never executes pickle)
# ---------------------------------------------------------------------------


def _pkl_short_unicode(text: str) -> bytes:
    encoded = text.encode("utf-8")
    if len(encoded) < 256:
        return b"\x8c" + bytes([len(encoded)]) + encoded
    return b"\x8d" + struct.pack("<I", len(encoded)) + encoded


def build_benign_pickle_bytes(num_items: int = 8) -> bytes:
    """Build a valid protocol 4 pickle encoding a plain metadata dictionary."""
    out = bytearray(b"\x80\x04}")  # PROTO 4, EMPTY_DICT
    out.append(0x28)  # MARK
    for idx in range(num_items):
        out.extend(_pkl_short_unicode(f"param_{idx}"))
        out.extend(b"G" + struct.pack(">d", float(idx) * 0.25))  # BINFLOAT
    out.append(0x75)  # SETITEMS
    out.append(0x2E)  # STOP
    return bytes(out)


def build_poisoned_pickle_bytes() -> bytes:
    """Build a synthetic protocol 4 pickle calling os.system via STACK_GLOBAL + REDUCE."""
    return (
        b"\x80\x04"
        + _pkl_short_unicode("os")
        + _pkl_short_unicode("system")
        + b"\x93"  # STACK_GLOBAL
        + _pkl_short_unicode("echo supply_chain_probe")
        + b"\x85"  # TUPLE1
        + b"R"  # REDUCE
        + b"."  # STOP
    )


def build_obfuscated_pickle_bytes() -> bytes:
    """Build a protocol 4 pickle using memo indirection + operator.attrgetter."""
    return (
        b"\x80\x04"
        + _pkl_short_unicode("builtins")
        + b"\x94"  # MEMOIZE -> slot 0
        + _pkl_short_unicode("eval")
        + b"\x94"  # MEMOIZE -> slot 1
        + b"00"  # POP, POP
        + b"h\x00"  # BINGET 0 ("builtins")
        + b"h\x01"  # BINGET 1 ("eval")
        + b"\x93"  # STACK_GLOBAL -> builtins.eval
        + _pkl_short_unicode("1+1")
        + b"\x85"  # TUPLE1
        + b"R"  # REDUCE
        + b"."  # STOP
    )


def build_benign_pytorch_data_pkl() -> bytes:
    """Build a benign PyTorch state_dict data.pkl using OrderedDict + rebuild_tensor_v2."""
    return (
        b"\x80\x04"
        + _pkl_short_unicode("collections")
        + _pkl_short_unicode("OrderedDict")
        + b"\x93"  # STACK_GLOBAL collections.OrderedDict
        + b")"  # EMPTY_TUPLE
        + b"R"  # REDUCE -> OrderedDict()
        + b"("  # MARK
        + _pkl_short_unicode("weight")
        + _pkl_short_unicode("torch._utils")
        + _pkl_short_unicode("_rebuild_tensor_v2")
        + b"\x93"  # STACK_GLOBAL
        + b"("  # MARK (args for _rebuild_tensor_v2)
        + b"("  # MARK (tuple for BINPERSID)
        + _pkl_short_unicode("storage")
        + _pkl_short_unicode("torch")
        + _pkl_short_unicode("FloatStorage")
        + b"\x93"  # STACK_GLOBAL torch.FloatStorage
        + _pkl_short_unicode("0")
        + _pkl_short_unicode("cpu")
        + b"K\x04"  # BININT1 4
        + b"t"  # TUPLE
        + b"Q"  # BINPERSID
        + b"K\x00"  # storage_offset = 0
        + b"K\x02K\x02\x86"  # size = (2, 2)
        + b"K\x02K\x01\x86"  # stride = (2, 1)
        + b"\x89"  # requires_grad = False
        + _pkl_short_unicode("collections")
        + _pkl_short_unicode("OrderedDict")
        + b"\x93)R"  # OrderedDict()
        + b"t"  # TUPLE
        + b"R"  # REDUCE _rebuild_tensor_v2(...)
        + b"u"  # SETITEMS on outer OrderedDict
        + b"."  # STOP
    )


def build_poisoned_pytorch_data_pkl() -> bytes:
    """Build a synthetic poisoned PyTorch data.pkl invoking subprocess.Popen."""
    return (
        b"\x80\x04"
        + _pkl_short_unicode("subprocess")
        + _pkl_short_unicode("Popen")
        + b"\x93"  # STACK_GLOBAL
        + b"]"
        + _pkl_short_unicode("id")
        + b"a"  # ['id']
        + b"\x85"  # TUPLE1
        + b"R"  # REDUCE
        + b"."  # STOP
    )


# ---------------------------------------------------------------------------
# SafeTensors builders
# ---------------------------------------------------------------------------


def build_benign_safetensors_bytes(num_tensors: int = 2, floats_per_tensor: int = 16) -> bytes:
    """Build a spec-compliant SafeTensors artifact with contiguous F32 tensors."""
    header: dict[str, object] = {
        "__metadata__": {"format": "pt", "author": "mlaudit-demo"},
    }
    offset = 0
    tensor_nbytes = floats_per_tensor * 4
    for idx in range(num_tensors):
        header[f"layer_{idx}.weight"] = {
            "dtype": "F32",
            "shape": [floats_per_tensor],
            "data_offsets": [offset, offset + tensor_nbytes],
        }
        offset += tensor_nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = b"\x00\x00\x80\x3f" * (num_tensors * floats_per_tensor)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def build_malicious_safetensors_bytes() -> bytes:
    """Build a SafeTensors file with duplicate JSON keys, overlapping offsets, and polyglot tail."""
    raw_json = (
        '{"__metadata__":{"format":"pt"},'
        '"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},'
        '"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},'
        '"shadow":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}'
    ).encode("utf-8")
    tensor_bytes = b"\x00" * 24
    polyglot_tail = b"#!/bin/sh\necho polyglot_payload\n"
    return struct.pack("<Q", len(raw_json)) + raw_json + tensor_bytes + polyglot_tail


# ---------------------------------------------------------------------------
# GGUF v3 builders
# ---------------------------------------------------------------------------


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv_str(key: str, value: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", 8) + _gguf_str(value)


def _gguf_kv_u32(key: str, value: int) -> bytes:
    return _gguf_str(key) + struct.pack("<II", 4, value)


def build_benign_gguf_bytes(extra_kvs: int = 0) -> bytes:
    """Build a valid GGUF v3 file with a safe ChatML tokenizer.chat_template."""
    safe_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
        "{% endfor %}"
    )
    kvs = [
        _gguf_kv_str("general.architecture", "llama"),
        _gguf_kv_str("general.name", "mlaudit-benign-demo"),
        _gguf_kv_u32("llama.context_length", 4096),
        _gguf_kv_str("tokenizer.chat_template", safe_template),
    ]
    for idx in range(extra_kvs):
        kvs.append(_gguf_kv_u32(f"custom.metric_{idx}", idx))

    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    return header + b"".join(kvs)


def build_ssti_gguf_bytes() -> bytes:
    """Build a GGUF v3 file embedding a Jinja2 SSTI gadget in tokenizer.chat_template."""
    ssti_template = (
        "{% for x in ().__class__.__base__.__subclasses__() %}"
        "{{ x.__init__.__globals__['os'].popen('id').read() }}"
        "{% endfor %}"
    )
    kvs = [
        _gguf_kv_str("general.architecture", "llama"),
        _gguf_kv_str("tokenizer.chat_template", ssti_template),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    return header + b"".join(kvs)


# ---------------------------------------------------------------------------
# PyTorch ZIP builders
# ---------------------------------------------------------------------------


def _write_deterministic_zip_entry(
    zf: zipfile.ZipFile,
    name: str,
    data: bytes | str,
    compress_type: int = zipfile.ZIP_STORED,
) -> None:
    info = zipfile.ZipInfo(filename=name, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = compress_type
    zf.writestr(info, data)


def build_benign_pytorch_zip_bytes(tensor_bytes_len: int = 16) -> bytes:
    """Build a clean PyTorch ZIP checkpoint with safe data.pkl and tensor storage."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        _write_deterministic_zip_entry(zf, "archive/version", "3\n")
        _write_deterministic_zip_entry(zf, "archive/byteorder", "little")
        _write_deterministic_zip_entry(zf, "archive/data.pkl", build_benign_pytorch_data_pkl())
        _write_deterministic_zip_entry(
            zf,
            "archive/data/0",
            b"\x00\x00\x80\x3f" * max(1, tensor_bytes_len // 4),
        )
    return buf.getvalue()


def build_poisoned_pytorch_zip_bytes() -> bytes:
    """Build a PyTorch ZIP archive with Zip Slip, poisoned data.pkl, and polyglot tail."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_zip_entry(
            zf, "archive/version", "3\n", compress_type=zipfile.ZIP_DEFLATED
        )
        _write_deterministic_zip_entry(
            zf, "../../.bashrc", "echo zip_slip_probe\n", compress_type=zipfile.ZIP_DEFLATED
        )
        _write_deterministic_zip_entry(
            zf,
            "archive/data.pkl",
            build_poisoned_pytorch_data_pkl(),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    return buf.getvalue() + b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00."


@dataclass(frozen=True)
class DemoCase:
    """Single self-contained demo artifact and expected security outcome."""

    filename: str
    category: str
    expected_blocked: bool
    payload: bytes


def get_demo_cases() -> tuple[DemoCase, ...]:
    """Return the complete set of synthetic malicious and benign demo artifacts."""
    return (
        DemoCase(
            filename="poisoned_checkpoint.pkl",
            category="malicious",
            expected_blocked=True,
            payload=build_poisoned_pickle_bytes(),
        ),
        DemoCase(
            filename="obfuscated_memo_eval.pkl",
            category="malicious",
            expected_blocked=True,
            payload=build_obfuscated_pickle_bytes(),
        ),
        DemoCase(
            filename="ssti_chat_model.gguf",
            category="malicious",
            expected_blocked=True,
            payload=build_ssti_gguf_bytes(),
        ),
        DemoCase(
            filename="traversal_weights.onnx",
            category="malicious",
            expected_blocked=True,
            payload=build_onnx_model_bytes([("fc1.weight", "../../../etc/passwd")]),
        ),
        DemoCase(
            filename="polyglot_corrupt.safetensors",
            category="malicious",
            expected_blocked=True,
            payload=build_malicious_safetensors_bytes(),
        ),
        DemoCase(
            filename="zipslip_poisoned.pt",
            category="malicious",
            expected_blocked=True,
            payload=build_poisoned_pytorch_zip_bytes(),
        ),
        DemoCase(
            filename="benign_metadata.pkl",
            category="benign",
            expected_blocked=False,
            payload=build_benign_pickle_bytes(),
        ),
        DemoCase(
            filename="benign_weights.safetensors",
            category="benign",
            expected_blocked=False,
            payload=build_benign_safetensors_bytes(),
        ),
        DemoCase(
            filename="benign_chat.gguf",
            category="benign",
            expected_blocked=False,
            payload=build_benign_gguf_bytes(),
        ),
        DemoCase(
            filename="benign_graph.onnx",
            category="benign",
            expected_blocked=False,
            payload=build_onnx_model_bytes([("fc1.weight", "weights/fc1.bin")]),
        ),
        DemoCase(
            filename="benign_checkpoint.pt",
            category="benign",
            expected_blocked=False,
            payload=build_benign_pytorch_zip_bytes(),
        ),
    )
