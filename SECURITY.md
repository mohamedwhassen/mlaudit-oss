# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Threat Model and Safety Guarantees

`mlaudit` is a static, fail-closed supply-chain scanner for serialized AI/ML model files.

- **Zero code execution**: `mlaudit` never executes deserialized model payloads. Pickle inspection uses Python's `pickletools.genops()` opcode iterator with an abstract stack simulator and never invokes pickle deserialization.
- **Zero third-party runtime dependencies**: `mlaudit` relies exclusively on the Python 3.10+ standard library, eliminating transitive dependency supply-chain exposure.
- **Fail-closed parsing**: Truncated streams, malformed wire encodings, integer overflows, duplicate JSON keys, zip bombs, and deeply nested protobuf structures emit high/critical findings rather than silently passing.
- **Resource bounds**: Pre-stat file size caps, decompression ratio limits, and opcode/field/recursion caps protect CI runners against denial-of-service inputs.

## Reporting a Vulnerability

If you discover a scanner bypass, parser crash, denial-of-service vector, or security issue in `mlaudit`:

1. Do **not** open a public issue with a live exploit before coordinated disclosure.
2. Email **mohamedwhassen@gmail.com** with:
   - Affected file format and scanner module
   - Minimal synthetic proof-of-concept or reproduction steps
   - Expected finding vs actual scanner output
3. You will receive an acknowledgement within 72 hours and a coordinated fix timeline.
