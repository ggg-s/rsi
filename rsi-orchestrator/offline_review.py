#!/usr/bin/env python3
"""CLI entrypoint wrapper for rsi_orchestrator.verification.offline_review."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rsi_orchestrator.verification.offline_review import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
