"""Reproducible benchmark runner for mlaudit scanners."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python3 benchmarks/run_benchmark.py` without editable install.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlaudit.cli import run_benchmark  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible mlaudit scanner benchmarks.")
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Iterations per workload (default: 100).",
    )
    args = parser.parse_args()
    return run_benchmark(iterations=args.iterations)


if __name__ == "__main__":
    raise SystemExit(main())
