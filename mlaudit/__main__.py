"""Entry point for `python3 -m mlaudit`."""

from __future__ import annotations

import sys

from mlaudit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
