"""Env-gated transfer/task submission failure injector for negative/recovery verification.

Zero side effects unless ``MOCK_INJECT_SUBMIT_FAIL`` is explicitly set in the environment.
"""

from __future__ import annotations

import os

_INSTALLED = False
_COUNT = 0


def should_fail() -> bool:
    """Return True when ``MOCK_INJECT_SUBMIT_FAIL`` triggers on this submission."""
    global _COUNT
    spec = os.environ.get("MOCK_INJECT_SUBMIT_FAIL", "").strip()
    if not spec or spec in ("0", "false", "off"):
        return False
    _COUNT += 1
    if spec in ("1", "true", "always"):
        return True
    if spec.isdigit():
        return _COUNT == int(spec)
    return False


def reset() -> None:
    global _COUNT
    _COUNT = 0


def install() -> bool:
    global _INSTALLED
    if not os.environ.get("MOCK_INJECT_SUBMIT_FAIL", "").strip():
        return False
    _INSTALLED = True
    return True
