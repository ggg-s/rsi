"""Controllable-delay hardware leaf for stage-4 barrier probing.

Only the *hardware side effect* (the DMA byte move) is a leaf; the delay is
attached to that leaf so every queue / event table / hwm / lock / ref count
under audit keeps running for real.

``realenv.install_dma_leaf`` installs a real CPU ``memmove`` hook on
``mock_torch_npu.p4_ops.on_swap_blocks_batch``.  This module wraps that hook
once with a sleep of ``delay_ms`` *before* the move, which models a device DMA
that occupies the hardware for N ms.  Because ``NPUDmaCopyBackend._copy_loop``
records its completion ``Event`` only *after* ``copy_blocks`` returns, the
event genuinely reflects leaf completion; the sleep therefore widens the
"launched but not yet registered" window between ``launch_copy`` and the
event-list append.
"""
from __future__ import annotations

import threading
import time

import realenv

DELAY = {"ms": 0.0}
D = {
    "started": 0,       # leaf invocations that reached the hardware
    "done": 0,          # leaf invocations whose byte move completed
    "inflight": 0,      # currently inside the leaf
    "bytes": 0,
    "last_start": 0.0,
    "last_done": 0.0,
    "timeline": [],     # (phase, ts, detail)
}
_LOCK = threading.Lock()


def install(delay_ms: float = 0.0, enable_copy: bool = True) -> dict:
    """Install (once) the delaying wrapper; set/adjust the delay."""
    DELAY["ms"] = float(delay_ms)
    if D.get("_wrapped"):
        return D
    realenv.install_dma_leaf(enable_copy=enable_copy)
    from mock_torch_npu import p4_ops

    inner = p4_ops.on_swap_blocks_batch

    def hook(*a, **k):
        with _LOCK:
            D["started"] += 1
            D["inflight"] += 1
            D["last_start"] = time.time()
            D["timeline"].append(("start", D["last_start"], D["started"]))
        ms = DELAY["ms"]
        try:
            if ms > 0:
                time.sleep(ms / 1000.0)
            return inner(*a, **k)
        finally:
            with _LOCK:
                D["done"] += 1
                D["inflight"] -= 1
                D["last_done"] = time.time()
                D["timeline"].append(("done", D["last_done"], D["done"]))

    hook._delay_wrapped = True
    p4_ops.on_swap_blocks_batch = hook
    D["_wrapped"] = True
    return D


def set_delay(delay_ms: float) -> None:
    DELAY["ms"] = float(delay_ms)


def snapshot() -> dict:
    with _LOCK:
        return {k: (list(v) if isinstance(v, list) else v)
                for k, v in D.items() if k != "_wrapped"}


def wait_done(at_least: int, timeout: float = 5.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _LOCK:
            if D["done"] >= at_least:
                return True
        time.sleep(0.002)
    return False


def wait_started(at_least: int, timeout: float = 5.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _LOCK:
            if D["started"] >= at_least:
                return True
        time.sleep(0.002)
    return False


def reset_timeline() -> None:
    with _LOCK:
        D["timeline"] = []
