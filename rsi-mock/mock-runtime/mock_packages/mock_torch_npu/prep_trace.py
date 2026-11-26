"""NPUModelRunner 热方法调用子树帧级墙钟定位（#558 剩余 160ms 深挖 + #561 attn metadata）。

支持两个目标（各自独立开关/输出文件，默认全关零开销）：

  - MOCK_PREP_TRACE=1 → 对 NPUModelRunner._prepare_inputs 调用子树帧级记账
    输出 MOCK_PREP_TRACE_FILE（默认 /tmp/prep_trace.txt）
  - MOCK_ATTN_TRACE=1  → 对 NPUModelRunner._build_attention_metadata 调用子树帧级记账
    输出 MOCK_ATTN_TRACE_FILE（默认 /tmp/attn_trace.txt）

机制：对目标方法的**整个调用子树**做 sys.settrace 帧级计时——每次进入目标方法起
depth=1，向下 call 递增、return 递减，只在子树内的 Python 帧记账（按「文件:函数」聚合）：

  - C 层 torch op（aten::* 等）不产生 Python 帧 → 天然不单列，其耗时**归并到
    调用它的 Python 帧**（这正是「哪个 Python 段最重」要的口径）
  - 同 seg_timer 在**同一线程**内 settrace（wrap 本身就是 execute_model 的一部分，
    天然规避 sys.setprofile 跨线程漏采的问题）

输出：每段一次子树累计 = TOP 25 函数（累计 ms + 调用次数）。

纯 mock 侧诊断件（mock_packages），默认关零开销；不留真源码改动。
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import defaultdict
from typing import Any, Callable


def enabled(env: str) -> bool:
    return os.environ.get(env, "0") == "1"


def _make_profiler(out_file: str, target_names: tuple[str, ...]) -> Callable:
    """构造一个绑定 out_file 的帧记账 profiler + 采样器包装。

    返回 (settrace_fn, restore_settrace)。

    注意：sys.settrace 是**线程级**的——必须在 execute_model 所在线程内设置；
    这里由 wrap（正是 execute_model 同线程）负责 set 与 restore。
    """
    accum: dict[str, float] = defaultdict(float)   # 函数键 -> 累计秒
    cnt: dict[str, int] = defaultdict(int)          # 函数键 -> 调用次数
    depth = [0]                                     # 子树深度（>0 才记账）
    cur: list = [None]                              # 当前最内层 Python 帧
    t0: list = [0.0]                                # 当前最内层帧开始时间
    lock = threading.Lock()
    active = [True]

    def _key(frame: Any) -> str:
        code = frame.f_code
        name = getattr(code, "co_qualifiedname", code.co_name)
        line = code.co_firstlineno
        return f"{code.co_filename.split('/')[-1]}:{name}@{line}"

    def _on_call(frame: Any, arg: Any) -> Any:
        if active[0] and (depth[0] > 0 or frame.f_code.co_name in target_names):
            depth[0] += 1
            # 记下"离开当前帧"的时间后再切换
            if cur[0] is not None:
                with lock:
                    accum[_key(cur[0])] += time.perf_counter() - t0[0]
            cur[0] = frame
            t0[0] = time.perf_counter()
            with lock:
                cnt[_key(frame)] += 1
        return trace_callback

    def _on_return(frame: Any, arg: Any) -> Any:
        if active[0] and depth[0] > 0 and frame is cur[0]:
            now = time.perf_counter()
            with lock:
                accum[_key(frame)] += now - t0[0]
            depth[0] -= 1
            # 切回父帧继续累计（父帧后续行 + C op 归父帧）
            if depth[0] > 0 and frame.f_back is not None:
                cur[0] = frame.f_back
                t0[0] = now
            else:
                cur[0] = None
                t0[0] = 0.0
        return trace_callback

    def trace_callback(frame: Any, event: str, arg: Any) -> Any:
        if not active[0]:
            return None
        if event == "call":
            return _on_call(frame, arg)
        if event == "return":
            return _on_return(frame, arg)
        if event == "exception":
            return trace_callback
        return trace_callback

    def _dump() -> None:
        with lock:
            snap = {k: v for k, v in accum.items()}
            cc = {k: v for k, v in cnt.items()}
        total = sum(snap.values())
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(f"== prep trace (call subtree, cumulative ms) ==\n"
                        f"total_acct={total * 1000:.1f}ms\n")
                # 同 _prepare_inputs 子树，但排除 callee 内部自累计的重复——按原样输出
                for k, v in sorted(snap.items(), key=lambda kv: kv[1],
                                   reverse=True)[:25]:
                    f.write(f"{v * 1000:9.2f}ms  "
                            f"{cc.get(k, 0):6d}c  {k}\n")
        except Exception:  # noqa: BLE001
            pass

    def start() -> None:
        active[0] = True
        sys.settrace(trace_callback)

    def stop() -> None:
        active[0] = False
        sys.settrace(None)
        _dump()

    return start, stop


def _make_installer(target_name: str, env: str, file_env: str, default_file: str) -> Callable[[], None]:
    """为单个 NPUModelRunner 方法生成惰性 wrap（懒 watch 同 seg_timer）。"""
    import threading as _th

    _INSTALLED = [False]

    def install() -> None:
        if not enabled(env):
            return

        def _wrap() -> None:
            if _INSTALLED[0]:
                return
            import sys as _sys
            mod = _sys.modules.get("vllm_ascend.worker.model_runner_v1")
            if mod is None:
                return
            cls = getattr(mod, "NPUModelRunner", None)
            if cls is None:
                return
            fn = getattr(cls, target_name, None)
            if fn is None or getattr(fn, "_prep_traced", False):
                return
            out_file = os.environ.get(file_env, default_file)
            start, stop = _make_profiler(out_file, (target_name,))

            def wrapper(self: Any, *a: Any, **k: Any) -> Any:
                start()
                try:
                    return fn(self, *a, **k)
                finally:
                    stop()

            wrapper.__name__ = fn.__name__
            wrapper.__module__ = fn.__module__
            wrapper.__doc__ = fn.__doc__
            try:
                setattr(cls, target_name, wrapper)
                wrapper._prep_traced = True  # type: ignore[attr-defined]
                fn._prep_traced = True  # type: ignore[attr-defined]
            except Exception:
                return
            _INSTALLED[0] = True

        idle = 0

        def _watch() -> None:
            nonlocal idle
            while True:
                try:
                    if _wrap():
                        return
                    idle += 1
                except Exception:  # noqa: BLE001
                    idle += 1
                if idle > 2000:  # ~10min 无加载则停
                    return
                time.sleep(0.3)

        _th.Thread(target=_watch, daemon=True, name=f"prep-trace-watch-{target_name}").start()

    return install


_install_prep = _make_installer("_prepare_inputs", "MOCK_PREP_TRACE", "MOCK_PREP_TRACE_FILE", "/tmp/prep_trace.txt")
_install_attn = _make_installer(
    "_build_attention_metadata", "MOCK_ATTN_TRACE", "MOCK_ATTN_TRACE_FILE", "/tmp/attn_trace.txt"
)


def install() -> None:
    """MOCK_PREP_TRACE / MOCK_ATTN_TRACE 各自按开关 wrap 对应热方法。"""
    _install_prep()
    _install_attn()
