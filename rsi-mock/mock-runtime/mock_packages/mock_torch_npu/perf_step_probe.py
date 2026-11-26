"""mock 关键路径墙钟打点诊断件（#512 decode 耗时定位，2026-10-29）。

主人要求「直接改代码对怀疑的地方打点统计计时」——本诊断件以 **monkey-patch 包装**
（不动 mock 源码）对怀疑段打 `perf_counter_ns` 墙钟：

  - `guard.has_npu_semantic_arg` —— 守卫命中路径的语义判定段（`_has_npu_semantic_arg`）
  - `guard.result_like`          —— zeros 结构替身构造全段（`_result_like`，嵌套 pool）
  - `guard.pool_zeros`           —— 池化 + zero_ 段（`_pool_zeros`）
  - `kv.transfer_read/write`     —— KV 传输（`fake_engine.batch_transfer_sync_read/write`）
  - `vllm_step/schedule/update`  —— EngineCore.scheduler（P/D 引擎进程）
  - `vllm_forward`               —— ModelRunnerV1.execute_model（worker 进程）

vllm 框架段为**惰性 wrap**：只读 `sys.modules`、等 vllm 自身引导链完整加载后才 monkey-patch
（绝不在 sitecustomize 早期主动 import vllm——会以错误顺序拉起 vllm_ascend 导入链触发
fused_moe circular import 崩溃，2026-10-29 实测）。

每个段聚合 count/sum/avg/max + p50/p95（近似，见 `_SAMPLE_CAP` 说明）；每 `_FLUSH_EVERY`
次 record 追加一行累计态 JSONL 到 `MOCK_STEP_PROBE_FILE`（默认 `/tmp/mock_step_probe.jsonl`）。

**开关**：`MOCK_STEP_PROBE=1`（默认关）由 `sitecustomize` 注入，默认不 import 零行为变化。
**残留纪律**：纯诊断件，保留为甩诊断能力（默认关 = 无行为影响）；owner 若不需要可整文件移除
（sitecustomize 一个 gated 分支 + 本文件）。
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

_SEG_NAMES = (
    "sem",
    "result_like",
    "pool_zeros",
    "kv_read",
    "kv_write",
    # ★2026-10-29 下钻：vllm v1 框架每步段（EngineCore 进程打 step/schedule/update，
    #   worker 进程打 forward；sitecustomize 各进程各自 wrap，缺类不阻断）
    "vllm_step",
    "vllm_schedule",
    "vllm_forward",
    "vllm_update",
)
_SAMPLE_CAP = 4096  # 环形留存样本上限：p50/p95 为 cap 后近似（诊断轮够用）；sum/avg/max 精确。
_FLUSH_EVERY = 256  # 每 N 次 record 后台式落一行聚合（控制 IO 频率）


def enabled() -> bool:
    return os.environ.get("MOCK_STEP_PROBE", "0") == "1"


class _Probe:
    """分段时间聚合器（单例；worker 内行锁保护）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cnt: dict[str, int] = {}
        self._sum_ns: dict[str, int] = {}
        self._max_ns: dict[str, int] = {}
        self._samples: dict[str, list[int]] = {}
        self._events = 0
        # ★#512：每 worker 独立文件（加 pid 后缀）——多 worker 追加同一文件时
        #   最后一行不代表同一进程，sum/avg 无法横向比对。P/D 多个 TP worker
        #   各自落 <base>.<pid>.jsonl，逐 worker 分析才可比。
        base = os.environ.get(
            "MOCK_STEP_PROBE_FILE", "/tmp/mock_step_probe.jsonl")
        self._dump_path = f"{base}.{os.getpid()}.jsonl"

    def record(self, seg: str, dt_ns: int) -> None:
        if dt_ns < 0:  # 时钟异常防御
            return
        with self._lock:
            self._cnt[seg] = self._cnt.get(seg, 0) + 1
            self._sum_ns[seg] = self._sum_ns.get(seg, 0) + dt_ns
            self._max_ns[seg] = max(self._max_ns.get(seg, 0), dt_ns)
            sam = self._samples.setdefault(seg, [])
            if len(sam) < _SAMPLE_CAP:
                sam.append(dt_ns)
            else:
                # 环形覆盖末尾样本：保证内存有界；p 值近似
                sam[self._events % _SAMPLE_CAP] = dt_ns
            self._events += 1
            if self._events % _FLUSH_EVERY == 0:
                self._dump_locked()

    def _dump_locked(self) -> None:
        try:
            import json as _json
            with open(self._dump_path, "a", encoding="utf-8") as f:
                f.write(_json.dumps({"type": "step_probe", **self._stats_locked()},
                                    ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 打点落盘失败不阻断
            pass

    def _stats_locked(self) -> dict[str, Any]:
        out: dict[str, Any] = {"events": self._events}
        for seg in sorted(self._cnt):
            cnt = self._cnt.get(seg, 0)
            if cnt == 0:
                continue
            sam = sorted(self._samples.get(seg, []))
            p50 = sam[len(sam) // 2] if sam else 0
            p95 = sam[int(len(sam) * 0.95) - 1] if len(sam) > 1 else 0
            out[seg] = {
                "cnt": cnt,
                "sum_ms": round(self._sum_ns.get(seg, 0) / 1e6, 3),
                "avg_us": round((self._sum_ns.get(seg, 0) / cnt) / 1e3, 2),
                "p50_us": round(p50 / 1e3, 2),
                "p95_us": round(p95 / 1e3, 2),
                "max_us": round(self._max_ns.get(seg, 0) / 1e3, 2),
            }
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats_locked()

    def flush(self) -> None:
        with self._lock:
            self._dump_locked()

    def reset(self) -> None:
        with self._lock:
            self._cnt.clear()
            self._sum_ns.clear()
            self._max_ns.clear()
            self._samples.clear()
            self._events = 0


_PROBE: Optional[_Probe] = None


def stats() -> dict[str, Any]:
    """打点聚合（供诊断/测试读取；未启用时返回空）。"""
    if _PROBE is None:
        return {"enabled": False}
    return {"enabled": True, **_PROBE.stats()}


def flush() -> None:
    if _PROBE is not None:
        _PROBE.flush()


def reset() -> None:
    if _PROBE is not None:
        _PROBE.reset()


# vllm v1 每步段惰性 wrap 目标（2026-10-29）：(模块 key, 类名, 属性, 段名)。
# ★时序铁则：站点启动早期（sitecustomize）绝不主动 import vllm——那会以错误
#   顺序拉起 vllm_ascend 导入链触发 fused_moe circular import 崩溃（实测）。
#   ⟹ 只读 sys.modules，等 vllm 由自身引导链完整加载后再 wrap（守护线程轮询，
#   每段仅 wrap 一次）；单测/某进程缺特定类/版本差异不阻断守卫段。
# 运行时版型（2026-10-29 实测 start_common.sh:41 PYTHONPATH=vllm_src:vllm_ascend_src）：
#   vllm v0.23 引擎循环入口：EngineCore.step（batch_queue 未开）或
#     step_with_batch_queue（默认开）；scheduler= vllm.v1.core.sched.scheduler.Scheduler；
#   ascend worker 前向类 = vllm_ascend.worker.model_runner_v1.NPUModelRunner.execute_model
#     （worker.py:520 装配；初版误用 ModelRunnerV1 导致 forward 采不到）。
_VLLM_TARGETS = (
    ("vllm.v1.engine.core", "EngineCore", "step_with_batch_queue", "vllm_step"),
    ("vllm.v1.engine.core", "EngineCore", "step", "vllm_step"),
    ("vllm.v1.core.sched.scheduler", "Scheduler", "schedule", "vllm_schedule"),
    ("vllm.v1.core.sched.scheduler", "Scheduler",
     "update_from_output", "vllm_update"),
    ("vllm_ascend.worker.model_runner_v1", "NPUModelRunner",
     "execute_model", "vllm_forward"),
    # ★#512：model_forward（≈模型纯 forward 墙钟）—— 与 execute_model 整段之差
    #   = execute_model 内 input/output 处理 + 同步/传输的开销。方法级 wrap 比
    #   load_model 后置 wrap 时序可靠（load_model 可能在 watch 就绪前已调用）。
    ("vllm_ascend.worker.model_runner_v1", "NPUModelRunner",
     "_model_forward", "model_fwd"),
)
_WRAPPED: set[tuple[str, str]] = set()  # (模块, 属性) 已 wrap
_VLLM_WATCH_STARTED = False
_VLLM_WATCH_IDLE_ITERS = 600  # 连续无新增 wrap 轮询次数上限（≈5 分钟）后停线程


def maybe_wrap_vllm_v1() -> int:
    """vllm 已加载即 wrap（每 (模块, 属性) 仅一次）；返回本次新增 wrap 数。
    只读 sys.modules，不执行任何 import，故无 import 时序风险。"""
    import sys
    done = 0
    for mod_name, cls_name, attr, seg in _VLLM_TARGETS:
        key = (mod_name, attr)
        if key in _WRAPPED:
            continue
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        try:
            cls = getattr(mod, cls_name)
            fn = getattr(cls, attr)
        except AttributeError:
            continue
        try:
            setattr(cls, attr, _wrap_ns(seg, fn, after=None))
            _WRAPPED.add(key)
            done += 1
        except Exception:  # noqa: BLE001
            pass
    return done


def _start_vllm_watch() -> None:
    """gated 后台守护线程：0.5s 轮询 sys.modules，vllm 一加载即 wrap 各段；
    连续 ~5 分钟无新增 wrap 后自停（避免长驻进程空转）。"""
    global _VLLM_WATCH_STARTED
    if _VLLM_WATCH_STARTED:
        return
    _VLLM_WATCH_STARTED = True

    def _loop() -> None:
        idle = 0
        while idle < _VLLM_WATCH_IDLE_ITERS:
            try:
                if maybe_wrap_vllm_v1() > 0:
                    idle = 0
                else:
                    idle += 1
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)

    threading.Thread(target=_loop, name="step_probe_vllm_watch",
                     daemon=True).start()


_PROF_ONCE_DONE = False
_PROF_AT_N = 1  # MOCK_TORCH_PROFILE=N：第 N 次 model_fwd 才 profile（默认 1）


def _dump_prof_table(prof: Any, out_file: str) -> None:
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(str(prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=100)))


def _dump_hot_stacks(prof: Any, out_file: str, names: list) -> None:
    """统计指定热 op（如 aten::select）最常出现的 Python 调用源（文件:行）。"""
    from collections import Counter
    c: Counter = Counter()
    total = 0
    for e in prof.events():
        if e.name in names:
            total += 1
            locs = [x for x in e.stack if isinstance(x, str) and ".py" in x]
            c[locs[0] if locs else "?"] += 1
    lines = [f"== hot {names} events: total={total} =="]
    for loc, n in c.most_common(20):
        lines.append(f"  {n:6d}  {loc}")
    with open(out_file, "a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(lines) + "\n")


def _prof_one_forward(fn: Callable, args: tuple, kwargs: dict,
                      tag: str = "model_fwd") -> Any:
    """`MOCK_TORCH_PROFILE=1` 时对首个 vllm_forward 做一次 CPU profiler 全表。

    定位「GLM forward 87% 耗时到底落在哪些 op」的最直接手段：
    torch.profiler 对首次 execute_model 全量采集 op 级 cpu_time_total。
    输出到 `MOCK_TORCH_PROFILE_FILE`（默认 /tmp/mock_torch_profile.txt）。
    """
    global _PROF_ONCE_DONE
    try:
        import torch
        from torch.autograd import profiler as _autograd_prof
        out_file = os.environ.get(
            "MOCK_TORCH_PROFILE_FILE", f"/tmp/mock_torch_profile_{tag}.txt")
        # execute_model 整段剖析（图化下钻）：带栈抓热点 op 的 Python 调用者
        _with_stack = tag == "vllm_forward" and os.environ.get(
            "MOCK_TORCH_PROFILE_STACK", "0") == "1"
        if _with_stack and hasattr(__import__("torch"), "profiler"):
            from torch.profiler import profile as _tp_profile  # type: ignore
            from torch.profiler import ProfilerActivity  # type: ignore
            with _tp_profile(  # type: ignore[misc]
                    activities=[ProfilerActivity.CPU],
                    record_shapes=True,
                    with_stack=True, with_flops=False) as prof:
                out = fn(*args, **kwargs)
            _dump_prof_table(prof, out_file)
            try:
                _dump_hot_stacks(prof, out_file, ["aten::select"])
            except Exception as _e:  # noqa: BLE001
                print(f"[step_probe] hot_stacks fail: {_e}", flush=True)
            return out
        with _autograd_prof.profile(  # type: ignore[misc]
                record_shapes=True, use_cpu=True) as prof:
            out = fn(*args, **kwargs)
        try:
            _dump_prof_table(prof, out_file)
            if _with_stack:
                _dump_hot_stacks(prof, out_file, ["aten::select"])
        except Exception as _e:  # noqa: BLE001 - dump 失败不阻断
            print(f"[step_probe] prof dump fail: {type(_e).__name__}: {_e}",
                  flush=True)
        return out
    finally:
        # 计数由上层 wrapper 管理（第 N 次触发），这里不重置
        pass


def _wrap_ns(seg: str, fn: Callable, after: Optional[Callable] = None) -> Callable:
    """包装：调用前记 t0，调用后以 dt 落入 seg 段；`after(out)` 可选后置钩子。"""
    import functools  # 局部 import 避免模块加载时开销

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _PROF_ONCE_DONE
        t0 = time.perf_counter_ns()
        try:
            if seg == "model_fwd":
                prof_env = os.environ.get("MOCK_TORCH_PROFILE", "0")
                if prof_env != "0":
                    _PROF_ONCE_DONE += 1
                    if _PROF_ONCE_DONE == int(prof_env):
                        out = _prof_one_forward(fn, args, kwargs, seg)
                    else:
                        out = fn(*args, **kwargs)
                else:
                    out = fn(*args, **kwargs)
            elif seg == "vllm_forward":
                # ★#512 图化下钻：对 execute_model **整段**（含前置 attn-metadata /
                #   后置；模型帧已被 MOCK_DECODE_GRAPH 短路）做 op 级 CPU profiler。
                #   用 MOCK_TORCH_PROFILE_VLLM_FWD=n（第 n 次 execute_model 采样，
                #   取回放稳态小 n 大），输出 /tmp/mock_torch_profile_vllm_forward.txt。
                prof_env = os.environ.get("MOCK_TORCH_PROFILE_VLLM_FWD", "0")
                if prof_env != "0":
                    _PROF_ONCE_DONE += 1
                    if _PROF_ONCE_DONE == int(prof_env):
                        out = _prof_one_forward(fn, args, kwargs, seg)
                    else:
                        out = fn(*args, **kwargs)
                else:
                    out = fn(*args, **kwargs)
            else:
                out = fn(*args, **kwargs)
            if after is not None:
                try:
                    after(out)
                except Exception:  # noqa: BLE001 - 后置钩子失败不阻断
                    pass
            return out
        finally:
            dt = time.perf_counter_ns() - t0
            # ★#512：逐 step 时间线（MOCK_STEP_TRACE=1，诊断）。只打关键段且限流
            #   （隔离 dt<100ms 的 schedule/update 噪音；forward/kv 全打）。
            if os.environ.get("MOCK_STEP_TRACE", "0") == "1":
                if seg in ("vllm_step", "vllm_forward", "kv_read", "model_fwd") \
                        or (seg == "vllm_update" and dt > 50_000_000):
                    print(f"[trace:{os.getpid()}] {seg} {dt / 1e6:.1f}ms",
                          flush=True)
            _PROBE.record(seg, dt)

    return wrapper


def install() -> bool:
    """只读包装 mock 守卫与 KV 传输的怀疑段。已在/未启用/守卫段失败返回 False；
    KV 传输段（依赖 mock_mooncake.fake_engine）为尽力而为，失败不阻断守卫段。"""
    global _PROBE
    if not enabled() or _PROBE is not None:
        return False
    try:
        import mock_torch_npu.std_op_npu_guard as _g

        probe = _Probe()
        # 守卫三段：语义判定 / zeros 构造全段（嵌套 pool) / 池化+zero_
        _g._has_npu_semantic_arg = _wrap_ns("sem", _g._has_npu_semantic_arg)
        _g._result_like = _wrap_ns("result_like", _g._result_like)
        _g._pool_zeros = _wrap_ns("pool_zeros", _g._pool_zeros)
        # KV 传输两端（尽力而为：单测环境无 fake_engine 时仅 warn）
        try:
            from mock_mooncake.fake_engine import MockTransferEngine
            MockTransferEngine.batch_transfer_sync_read = _wrap_ns(
                "kv_read", MockTransferEngine.batch_transfer_sync_read)
            MockTransferEngine.batch_transfer_sync_write = _wrap_ns(
                "kv_write", MockTransferEngine.batch_transfer_sync_write)
        except Exception as _ke:  # noqa: BLE001
            print(f"[step_probe] kv wrap skipped: "
                  f"{type(_ke).__name__}: {_ke}")
        # ★#512：contract op 级计时（MOCK_CONTRACT_PERF=1，诊断）。
        #   GLM 主计算（npu_quant_matmul/npu_dynamic_quant/…）不经守卫 ⟹ 每步
        #   上千次 mock op 的 zeros 构造 + dispatch 开销是 forward 大头候选 ⟹
        #   先量化每类 op 的调用次数/总耗时再决定压税手段。
        #   ⚠ wrapper 的 record 依赖全局 _PROBE ⟹ 必须在 `_PROBE = probe` **之后** wrap。
        _PROBE = probe
        if os.environ.get("MOCK_CONTRACT_PERF", "0") == "1":
            try:
                import sys as _sys
                from mock_torch_npu import npu_op_contracts as _oc
                _tn = _sys.modules.get("torch_npu")
                for _name, _fn in list(getattr(_oc, "_CONTRACTS", {}).items()):
                    _wfn = _wrap_ns(f"op:{_name}", _fn)
                    _oc._CONTRACTS[_name] = _wfn
                    setattr(_oc, _name, _wfn)
                    if _tn is not None:
                        setattr(_tn, _name, _wfn)
                print("[step_probe] contract ops wrapped: "
                      f"{len(_oc._CONTRACTS)}", flush=True)
            except Exception as _ce:  # noqa: BLE001
                print(f"[step_probe] contract wrap skip: "
                      f"{type(_ce).__name__}: {_ce}")
        _start_vllm_watch()
        return True
    except Exception as _e:  # noqa: BLE001
        print(f"[step_probe] install failed: {type(_e).__name__}: {_e}")
        return False
