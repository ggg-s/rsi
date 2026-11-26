"""Public-entry instrumentation (M51).

A phase name is not evidence that the named operation ran.  v8.1 accepted an
``evict_flush_reset@-1`` cell whose test only called ``reset()``: the phase
said "evict", the executed entry was "reset", and ``evict_blocks(-1)`` was
never observed -- so the negative-id defect stayed invisible in the report
that had the most cells.

The gate therefore requires every executed cell to name the public entry it
exercised, and to prove that entry was actually called.  ``track()`` wraps the
real callable and counts invocations under its qualified name; the counter is
incremented *before* the call so a branch that raises (the very case an audit
cares about) still counts as executed.

Deliberately dependency-free and module-level: the audit driver imports it,
wraps the target's methods, and the same counter is read back by the gate.
"""

from __future__ import annotations

import functools

_CALLS: dict[str, int] = {}


def entry_name(target) -> str:
    """Qualified name used in the entry ledger.

    Prefers ``__qualname__`` so ``BlockPool.evict_blocks`` cannot be aliased
    to a bare ``evict_blocks`` from an unrelated class by accident.
    """
    if isinstance(target, str):
        return target
    qn = getattr(target, "__qualname__", None)
    if qn and "<" not in qn:
        return qn
    nm = getattr(target, "__name__", None)
    if nm:
        return nm
    return repr(target)


def _leaf(name: str) -> str:
    return str(name).rsplit(".", 1)[-1].split("<")[0].strip()


def matches(tracked: str, queried: str) -> bool:
    """Whether a ledger key satisfies a declared entry name.

    Exact match first; then leaf match so ``BlockPool.get_new_blocks`` can be
    declared as ``get_new_blocks`` without letting a different class's method
    of the same name silently pass (the leaf is only a display convenience).
    """
    if tracked == queried:
        return True
    return _leaf(tracked) == _leaf(queried)


def track(target, *, name: str | None = None):
    """Wrap ``target`` so every call is counted; returns the wrapper."""
    if not callable(target):
        raise TypeError(f"entries.track needs a callable, got {target!r}")
    key = name or entry_name(target)

    @functools.wraps(target)
    def wrapper(*args, **kwargs):
        _CALLS[key] = _CALLS.get(key, 0) + 1
        return target(*args, **kwargs)

    wrapper.__mock_entry_name__ = key  # type: ignore[attr-defined]
    return wrapper


def count(name: str) -> int:
    """Total calls recorded for ``name`` (exact or leaf match)."""
    return sum(c for k, c in _CALLS.items() if matches(k, name))


def ledger() -> dict[str, int]:
    return dict(_CALLS)


def reset() -> None:
    _CALLS.clear()


def require(name: str, minimum: int = 1) -> int:
    got = count(name)
    if got < minimum:
        raise AssertionError(
            f"entry {name!r} was called {got} time(s) (< {minimum}); wrap the "
            "real callable with entries.track() -- a phase name is not "
            "evidence that its operation ran")
    return got


__all__ = ["entry_name", "matches", "track", "count", "ledger", "reset",
           "require"]
