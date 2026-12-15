"""Run inside an isolated child process, after optional device bootstrap."""
from __future__ import annotations

import runpy
import sys
import threading


def execute_probe(path: str, phase: str, entry: str | None, *, run_name: str) -> dict:
    namespace = runpy.run_path(path, run_name=run_name)
    probe = namespace.get("run_e2e")
    if not callable(probe):
        raise ValueError("case_script must define callable run_e2e(phase)")
    symbol = str(entry or namespace.get("ENTRY") or "").strip()
    parts = symbol.split(".")
    tracked = len(parts) >= 2 and not symbol.endswith(".py") and all(p.isidentifier() for p in parts)
    hits = 0

    def observe(frame, event, arg):
        nonlocal hits
        if event != "call" or frame.f_code.co_name != parts[-1]:
            return
        module = frame.f_globals.get("__name__", "")
        qualified = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
        if "." not in qualified and len(parts) > 2:
            instance = frame.f_locals.get("self")
            cls = frame.f_locals.get("cls")
            if instance is not None:
                cls = type(instance)
            if isinstance(cls, type):
                qualified = f"{cls.__qualname__}.{qualified}"
        actual = f"{module}.{qualified}"
        if actual == symbol or actual.endswith("." + symbol):
            hits += 1

    if tracked:
        sys.setprofile(observe)
        threading.setprofile(observe)
    try:
        result = probe(phase=phase)
    finally:
        if tracked:
            sys.setprofile(None)
            threading.setprofile(None)
    if not isinstance(result, dict) or "status" not in result:
        raise ValueError("run_e2e must return a dict containing status")
    # Only the runner may report profiler observations.
    result.pop("target_entry_checked", None)
    result.pop("target_entry_hits", None)
    if tracked:
        result.update(target_entry_checked=symbol, target_entry_hits=hits)
    return result
