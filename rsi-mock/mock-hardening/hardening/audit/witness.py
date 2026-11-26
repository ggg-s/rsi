"""Witness primitives: environment proof, reachability counters, control
groups, controllable async leaves, and reversible patching.

These are verification *shape* helpers.  They encode no knowledge of any
particular defect: a caller states what to count, what to toggle, and what
must stay invariant.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field


def env_witness() -> tuple[str, str]:
    """Return (PATCHED|STOCK|UNKNOWN, module) for the deployment patch entry.

    Prefer this over ad-hoc checks: it reads the module that actually
    implements the block-size resolution used by the scheduler config.
    """
    try:
        from vllm.v1.core import kv_cache_utils
        fn = getattr(kv_cache_utils, "resolve_kv_cache_block_sizes", None)
        mod = getattr(fn, "__module__", "") or ""
        if not mod:
            return "UNKNOWN", ""
        return ("PATCHED" if "vllm_ascend" in mod else "STOCK"), mod
    except Exception as e:  # pragma: no cover - diagnostics only
        return "UNKNOWN", f"{type(e).__name__}: {e}"


@dataclass
class CounterWitness:
    """Reachability witness: a path is only claimable if this is non-zero."""
    name: str
    value: int = 0

    def inc(self, n: int = 1) -> None:
        self.value += n

    def witness(self, expected_nonzero: bool = True) -> "CounterWitness":
        if expected_nonzero and self.value == 0:
            raise AssertionError(
                f"reachability witness {self.name!r} stayed 0: the path was "
                f"not exercised; record NA instead of PASS")
        return self

    def __repr__(self) -> str:
        return f"CounterWitness({self.name}={self.value})"


def run_control_group(fn, axis_values):
    """Execute the same probe over an axis's vertex values.

    Returns {value: result}.  A conclusion is only supportable when the
    results actually differ (sensitivity control); callers should assert
    that themselves with `distinct=True`.
    """
    out = {}
    for v in axis_values:
        out[v] = fn(v)
    return out


def require_distinct(results: dict, label: str):
    """Assert that a control group has discriminating power."""
    seen = [repr(v) for v in results.values()]
    if len(set(seen)) < 2:
        raise AssertionError(
            f"control group {label!r} is not discriminating: {results}")
    return results


@dataclass
class DelayLeaf:
    """Controllable asynchronous leaf.

    submit(payload, on_complete) queues work; on_complete is invoked only
    after release().  This opens the "submitted but not yet recorded" window
    deterministically (no sleeps, no timing races).
    """
    _pending: list = field(default_factory=list)
    _completed: list = field(default_factory=list)
    released: bool = False

    def submit(self, payload, on_complete) -> None:
        self._pending.append((payload, on_complete))
        if self.released:
            self._drain()

    def release(self) -> None:
        self.released = True
        self._drain()

    def _drain(self) -> None:
        while self._pending:
            payload, cb = self._pending.pop(0)
            self._completed.append(payload)
            cb(payload)

    @property
    def in_flight(self) -> int:
        return len(self._pending)

    @property
    def completed(self) -> list:
        return list(self._completed)


@contextlib.contextmanager
def patched(obj, attr: str, value):
    """Temporarily replace one attribute (reversible mutation, M18/J)."""
    missing = object()
    old = getattr(obj, attr, missing)
    setattr(obj, attr, value)
    try:
        yield obj
    finally:
        if old is missing:
            delattr(obj, attr)
        else:
            setattr(obj, attr, old)


def snapshot_bytes(buf) -> bytes:
    """Byte snapshot of a tensor-like object without assuming a framework."""
    try:
        import numpy as np
        if hasattr(buf, "detach"):
            buf = buf.detach().cpu().numpy()
        return memoryview(np.asarray(buf)).tobytes()
    except Exception:
        return bytes(buf)


def owner_isolation_check(targets, markers: dict, label: str = "ownership"):
    """Assert every third-party marker region is byte-identical afterwards.

    targets: iterable of tensor-like buffers that may be written.
    markers: {target_index: (offset, length, expected_bytes)} pre-seeded by
             another owner before the operation under test.
    """
    for idx, (off, ln, expected) in markers.items():
        got = snapshot_bytes(targets[idx])[off:off + ln]
        if got != expected:
            raise AssertionError(
                f"{label}: target {idx} bytes [{off}:{off+ln}] changed "
                f"({got[:16]!r} != {expected[:16]!r})")
    return True
