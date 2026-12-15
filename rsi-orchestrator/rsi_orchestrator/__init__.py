"""Orchestrate analysis, verification and evolution."""

# Source checkout support. Installed distributions resolve dependencies normally.
import sys
from pathlib import Path

for _name in ("rsi-analysis", "rsi-mock"):
    _source = Path(__file__).resolve().parents[2] / _name
    if (_source / _name.replace("-", "_") / "__init__.py").is_file() and str(_source) not in sys.path:
        sys.path.insert(0, str(_source))
