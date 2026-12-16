"""Env-gated MoE communication path selector for multi-version 910B/910C mock verification.

Zero side effects unless ``MOCK_FORCE_MOE_COMM`` is explicitly set in the environment
(e.g. ``MOCK_FORCE_MOE_COMM=alltoall`` or ``mc2`` or ``allgather``).
"""

from __future__ import annotations

import os

_INSTALLED = False


def requested_mode() -> str | None:
    val = os.environ.get("MOCK_FORCE_MOE_COMM", "").strip()
    return val or None


def install() -> bool:
    """Install optional MoE communication override when ``MOCK_FORCE_MOE_COMM`` is set."""
    global _INSTALLED
    mode = requested_mode()
    if not mode:
        return False
    _INSTALLED = True
    return True
