# mlaudit

Zero-dependency static supply-chain security scanner for serialized AI/ML model files.

`mlaudit` audits model checkpoints before they ever reach `torch.load()`, `llama.cpp`, `onnxruntime`, or `safetensors` loaders. It runs on pure Python 3.10+ standard library modules (`dependencies = []`), never executes deserialized payloads, fails closed on malformed or adversarial binaries, and exports SARIF 2.1.0 reports for GitHub Code Scanning and CI gates.

## Why mlaudit Exists

AI teams routinely download multi-gigabyte model artifacts from public registries, mirrors, and third-party fine-tuning pipelines. Those files are not inert arrays of floating-point numbers:

- **Python Pickle (`.pkl`, `.pickle`, legacy `.pt`/`.bin`)**: A stack-based bytecode virtual machine that executes arbitrary callables during deserialization (`GLOBAL`, `STACK_GLOBAL`, `INST`, `OBJ`, `NEWOBJ`, `REDUCE`, `BUILD`). Obfuscated payloads use memo indirection, dynamic string construction, `operator.attrgetter` chains, or concatenated streams after `STOP` to slip past naive keyword greps.
- **PyTorch ZIP Archives (`.pt`, `.pth`, `.bin`, `.ckpt`)**: Bundle `data.pkl` inside a ZIP container, adding Zip Slip (`../` and absolute member paths), zip bombs, duplicate central-directory member shadowing, symlinks, and trailing polyglot payloads after the ZIP End of Central Directory (EOCD).
- **GGUF (`.gguf` v2/v3)**: Embeds `tokenizer.chat_template` Jinja2 templates that downstream inference engines render at runtime. Malicious templates inject Server-Side Template Injection (SSTI) gadgets (`__class__`, `__mro__`, `__subclasses__`, `__globals__`, `cycler`, `joiner`, `lipsum`, `os.popen`, `subprocess`) or DoS header counts.
- **ONNX (`.onnx`)**: Protobuf `TensorProto.external_data` entries can declare directory traversal (`../../../etc/passwd`), absolute paths, UNC shares, or null-byte locations (CVE-2024-27318 / CVE-2024-5187 class), including inside nested `If`/`Loop` subgraph node attributes.
- **SafeTensors (`.safetensors`)**: Designed to eliminate code execution, yet vulnerable to parser-differential smuggling when headers contain duplicate JSON keys, overlapping or out-of-bounds `data_offsets`, hidden unreferenced gaps, invalid `__metadata__`, uint64 header-length DoS, or trailing polyglot binaries (ZIP, ELF, Pickle, shebang scripts).

Existing scanners often pull heavy third-party dependency trees (TensorFlow, h5py, protobuf, or custom runtimes), cover only Pickle, or silently skip corrupted headers. `mlaudit` covers all five formats in one lightweight, zero-dependency, fail-closed CLI and Python library.

## Architecture

```text
                    +------------------------------------+
                    |       mlaudit CLI / Library        |
                    |  scan | demo | benchmark | SARIF   |
                    +-----------------+------------------+
                                      |
                    +-----------------v------------------+
                    |          mlaudit.engine            |
                    |  1. Pre-stat max_file_size gate    |
                    |  2. Magic-byte sniffing > ext      |
                    |  3. Extension-mismatch detection   |
                    |  4. Deterministic SHA-256 hashing  |
                    +---+------+------+------+-------+---+
                        |      |      |      |       |
          +-------------+  +---+      |      +---+   +---------------+
          v                v          v          v                   v
  +---------------+ +------------+ +------+ +----------+ +--------------------+
  | pickle_scan   | | safetensors| | gguf | | onnx     | | pytorch_zip_scan   |
  | pickletools   | | strict u64 | | v2/3 | | pure-py  | | Zip Slip, bombs,   |
  | genops +      | | dup-key    | | KV + | | protobuf | | EOCD polyglots +   |
  | abstract VM   | | offsets +  | | SSTI | | wire     | | inner .pkl forward |
  | (proto 0-5)   | | polyglots  | | caps | | walker   | |                    |
  +---------------+ +------------+ +------+ +----------+ +--------------------+
```

### Rule Families

| Scanner | Rule Prefix | Key Detections |
| ------- | ----------- | -------------- |
| `pickle` | `MLA-PKL-*` | Dangerous modules/callables (`os`, `posix`, `nt`, `subprocess`, `builtins.eval/exec/__import__/compile/getattr`, `importlib`, `sys`, `shutil`, `socket`, `http`, `urllib`, `webbrowser`, `ctypes`, `pty`, `runpy`, `marshal`, `codecs`, `operator.attrgetter`, `pip`, `torch.hub.load`, `pydoc.locate`, `uuid._get_command_stdout`), dynamic/obfuscated `STACK_GLOBAL`, chained `REDUCE`/`NEWOBJ`/`OBJ`, `BUILD` dunder/global mutation, `EXT1`/`EXT2`/`EXT4`, concatenated multi-stream payloads, truncated/malformed streams |
| `safetensors` | `MLA-SFT-*` | Header `< 8` bytes, uint64 cap/overflow, header > file size, duplicate JSON keys (nested + root), non-UTF-8 / NaN JSON, strict `__metadata__` validation + SSTI/traversal check, inverted/OOB/overlapping/mismatched `data_offsets`, unreferenced gaps, trailing polyglot bytes |
| `gguf` | `MLA-GGUF-*` | Invalid magic/version (v2/v3 only), `tensor_count`/`kv_count`/`array`/`string` DoS caps, duplicate metadata keys, Jinja2 SSTI gadgets in `tokenizer.chat_template` and metadata (with BPE vocab false-positive protection), path traversal and NUL bytes, truncated KV/tensor headers |
| `onnx` | `MLA-ONNX-*` | Pure-Python protobuf walker across `ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `FunctionProto`, `SparseTensorProto`, and nested subgraphs; catches `../`, `..\`, `%2e%2e`, POSIX/Windows absolute paths, UNC shares, URI schemes, NUL bytes, overlong varint bombs, OOB lengths, and excessive nesting depth |
| `pytorch_zip` | `MLA-ZIP-*` | Zip Slip (`../`, absolute, UNC, NUL), zip-bomb compression ratio and bounded decompression caps, entry-count caps, duplicate central-directory names, POSIX symlinks, unexpected binary/script members, prepended and trailing EOCD polyglot bytes, inner `.pkl` forwarding to `pickle_scan` |
| `engine` | `MLA-ENG-*` | Pre-stat `max_file_size_bytes` DoS protection, extension-vs-magic-byte spoofing detection, unrecognized format fail-closed alerts |

## Installation

Requires Python 3.10 or newer. Zero runtime dependencies.

```bash
pip install -e .
```

For development and running tests:

```bash
pip install -e ".[dev]"
pytest -v
```

## Quickstart

### Run the self-contained security demo

```bash
python3 -m mlaudit demo
```

### Scan a model file or directory

```bash
# Human-readable report (exit 0 = clean, exit 1 = findings >= HIGH, exit 2 = I/O or CLI error)
mlaudit scan ./models/

# Strict CI mode (fails on MEDIUM+ and flags unlisted pickle callables)
mlaudit scan ./models/ --strict

# Machine-readable JSON report
mlaudit scan ./models/checkpoint.pt --json

# Export SARIF 2.1.0 for GitHub Code Scanning
mlaudit scan ./models/ --sarif mlaudit.sarif
```

### GitHub Actions CI Integration

```yaml
- name: Audit ML model artifacts
  run: |
    python3 -m mlaudit scan ./models --strict --sarif mlaudit.sarif
- name: Upload SARIF to GitHub Code Scanning
  if: always()
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: mlaudit.sarif
```

## Reproducible Demo Output (`python3 -m mlaudit demo`)

Every demo artifact is synthesized in memory using pure stdlib wire primitives with fixed deterministic metadata, so every run produces the exact same SHA-256 report digest:

```text
=== mlaudit v0.1.0 Self-Contained Supply-Chain Security Demo ===
All fixtures are generated in memory using pure stdlib; zero code is executed.

BEFORE mlaudit: Blindly loading untrusted model files exposes CI/training hosts to arbitrary RCE (pickle), Jinja2 SSTI (GGUF), arbitrary file read (ONNX), polyglot/parser-differential smuggling (SafeTensors), and Zip Slip (PyTorch ZIP).

AFTER mlaudit static gate:
Artifact                         Format       Expected  Gate     Exit  Findings / Top Rule
------------------------------------------------------------------------------------------
poisoned_checkpoint.pkl          pickle       BLOCK     BLOCKED  1     1 finding(s): MLA-PKL-001
obfuscated_memo_eval.pkl         pickle       BLOCK     BLOCKED  1     1 finding(s): MLA-PKL-001
ssti_chat_model.gguf             gguf         BLOCK     BLOCKED  1     1 finding(s): MLA-GGUF-006
traversal_weights.onnx           onnx         BLOCK     BLOCKED  1     1 finding(s): MLA-ONNX-002
polyglot_corrupt.safetensors     safetensors  BLOCK     BLOCKED  1     3 finding(s): MLA-SFT-005, MLA-SFT-011, MLA-SFT-013
zipslip_poisoned.pt              pytorch_zip  BLOCK     BLOCKED  1     3 finding(s): MLA-ZIP-007, MLA-ZIP-004, MLA-PKL-001
benign_metadata.pkl              pickle       CLEAN     CLEAN    0     0 findings
benign_weights.safetensors       safetensors  CLEAN     CLEAN    0     0 findings
benign_chat.gguf                 gguf         CLEAN     CLEAN    0     0 findings
benign_graph.onnx                onnx         CLEAN     CLEAN    0     0 findings
benign_checkpoint.pt             pytorch_zip  CLEAN     CLEAN    0     0 findings

Demo verification: 6/6 malicious artifacts blocked, 5/5 benign controls clean (0 false positives).
Deterministic report SHA-256: eff27b2cbba2cabbad8ac16edf1778490ba0a4c4e363ba2122ce5b075c4e98fe
```

## Comparison with Existing Model Scanners

| Capability | mlaudit (v0.1.0) | picklescan | modelscan | fickling |
| ---------- | ---------------- | ---------- | --------- | -------- |
| Runtime dependencies | **0 (stdlib only)** | Multiple (requests, etc.) | Heavy (h5py, tomlkit, optional TF) | Multiple (stdlib-ast + deps) |
| Static Pickle analysis (proto 0-5, no execution) | Yes (abstract stack + memo VM) | Yes (opcode scan) | Yes (opcode scan) | Yes (AST decompilation) |
| Dynamic `STACK_GLOBAL` & multi-stream pickle smuggling | Yes | Partial | Partial | Yes |
| PyTorch ZIP Zip Slip, bombs & EOCD polyglots | Yes | Partial (inner pickle) | Partial (inner pickle) | Partial |
| SafeTensors duplicate keys, offsets & polyglots | Yes | No | No | No |
| GGUF v2/v3 header caps & Jinja2 SSTI detection | Yes | No | No | No |
| ONNX `external_data` path traversal (pure-Python protobuf) | Yes | No | No | No |
| Magic-byte extension-spoofing detection | Yes | No | Limited | No |
| Native SARIF 2.1.0 export & deterministic SHA-256 provenance | Yes | No | No (JSON/text) | No |

Note: `picklescan`, `modelscan`, and `fickling` are valuable tools with complementary strengths (for example, `modelscan` also inspects Keras/HDF5/SavedModel layers and `fickling` offers deep Python AST decompilation of pickle programs). `mlaudit` focuses on zero-dependency, multi-format fail-closed CI gating across Pickle, PyTorch ZIP, SafeTensors, GGUF, and ONNX.

## Measured Benchmarks

Measured locally on macOS (Apple Silicon, Python 3.14.6) via `python3 benchmarks/run_benchmark.py --iterations 100`:

| Workload | Artifact Size | p50 Latency | p95 Latency | Throughput (Files/s) | Throughput (MB/s) |
| -------- | ------------- | ----------- | ----------- | -------------------- | ----------------- |
| `pickle` (500-item dict) | 9.7 KB | 0.728 ms | 0.828 ms | 1,336.1 | 12.6 |
| `safetensors` (1 MiB, 64 tensors) | 1,029.0 KB | 0.578 ms | 0.757 ms | 1,654.5 | 1,662.6 |
| `gguf` v3 (1,000 KV entries) | 32.4 KB | 1.134 ms | 1.329 ms | 856.1 | 27.1 |
| `onnx` (100 tensors + external_data) | 7.6 KB | 0.303 ms | 0.388 ms | 3,172.0 | 23.7 |
| `pytorch_zip` (1 MiB tensor + `data.pkl`) | 1,024.6 KB | 0.501 ms | 0.645 ms | 1,906.3 | 1,907.5 |

Reproduce on your own hardware:

```bash
python3 -m mlaudit benchmark --iterations 100
```

## Security & License

- See [SECURITY.md](SECURITY.md) for the threat model and vulnerability disclosure process.
- Released under the [MIT License](LICENSE).
- Author: Mohamed Walid Abd Alrzaak Hassen (`mohamedwhassen@gmail.com`).
- Repository: `https://github.com/mohamedwhassen/mlaudit-oss`
