"""execute_model 前置分段计时器（#558 decode 剩余 160ms 定位）。

MOCK_SEG_TIMER=1（默认关）时对 NPUModelRunner 的 6 个前置方法 monkey-patch
计时，每次调用 print `[seg] <方法名> <ms>`：

  _update_states / _prepare_inputs / _determine_batch_execution_and_padding /
  _build_attention_metadata / _sanitize_placeholder_input_ids_for_forward / _preprocess

这些都在 worker 的 execute_model 里、_model_forward（已被图化短路）之前跑，
是"回放步仍 ~160ms"的最大嫌疑区。纯 mock 侧诊断（只读 sys.modules 惰性
watch，绝不在 sitecustomize 早期 import vllm —— 同 perf_step_probe 口径）。
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

_ENV = "MOCK_SEG_TIMER"
_METHODS = (
    "_update_states",
    "_prepare_inputs",
    "_determine_batch_execution_and_padding",
    "_build_attention_metadata",
    "_sanitize_placeholder_input_ids_for_forward",
    "_preprocess",
)
_WATCH_STARTED = False


def enabled() -> bool:
    return os.environ.get(_ENV, "0") == "1"


def _wrap_seg(attr: str, fn: Any) -> Any:
    def wrapper(self: Any, *a: Any, **k: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return fn(self, *a, **k)
        finally:
            print(f"[seg] {attr} {(time.perf_counter() - t0) * 1000:.1f}ms",
                  flush=True)
    wrapper.__name__ = getattr(fn, "__name__", attr)
    wrapper.__module__ = getattr(fn, "__module__", "seg_timer")
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    return wrapper


def maybe_wrap() -> int:
    """vllm_ascend worker 已加载即 wrap（只读 sys.modules，不 import）。"""
    import sys

    done = 0
    mod = sys.modules.get("vllm_ascend.worker.model_runner_v1")
    if mod is None:
        return 0
    cls = getattr(mod, "NPUModelRunner", None)
    if cls is None:
        return 0
    for m in _METHODS:
        fn = getattr(cls, m, None)
        if fn is None or getattr(fn, "_seg_wrapped", False):
            continue
        try:
            setattr(cls, m, _wrap_seg(m, fn))
            getattr(cls, m)._seg_wrapped = True  # type: ignore[attr-defined]
            done += 1
        except Exception:  # noqa: BLE001
            pass
    return done


def install() -> None:
    """MOCK_SEG_TIMER=1 时起后台 watch 线程：vllm_ascend 加载后 wrap 前置方法。"""
    global _WATCH_STARTED
    if not enabled() or _WATCH_STARTED:
        return
    _WATCH_STARTED = True
    idle = 0
    prev = -1

    def _watch() -> None:
        nonlocal idle, prev
        while True:
            n = maybe_wrap()
            if n:
                idle = 0
                prev = n
            elif prev <= 0:
                idle += 1
            if idle > 2000:  # 卸载/从不加载：约 10min(0.3s 节拍)后停线程
                return
            time.sleep(0.3)

    threading.Thread(target=_watch, daemon=True,
                     name="seg-timer-watch").start()
