"""Unit test suite for rsi-analysis."""

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
_ANALYSIS_DIR = str(Path(__file__).resolve().parent.parent)
for _path in (_ANALYSIS_DIR, _TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)
