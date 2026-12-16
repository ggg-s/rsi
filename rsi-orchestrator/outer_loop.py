#!/usr/bin/env python3
"""CLI entrypoint wrapper for rsi_orchestrator.evolution.outer_loop."""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "rsi-analysis", _HERE.parent / "rsi-mock"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rsi_orchestrator.evolution.outer_loop import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
