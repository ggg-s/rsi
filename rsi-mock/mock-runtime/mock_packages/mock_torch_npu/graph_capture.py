"""mock decode 图化 —— 捕获一次 + 等效调用（MOCK_DECODE_GRAPH=1）。

背景（#512 + 真机对照，docs/50-71）：
- 真机 decode 用 FULL_DECODE_ONLY：按 batch_descriptor 分桶，首次捕获（78 层
  forward 真跑一次、NPU 记 kernel+地址），后续同形态仅 ``aclgraph.replay()`` +
  返回捕获 output —— **replay 分支不重跑 78 层**（acl_graph.py:257-258）。
- mock 无 NPU 图：78 层 Python 帧每次 decode 都串行跑 ~290ms/step。
- 本模块在 **execute_model 边界**（与 vllm 走 eager 还是 graph 分支无关、
  不碰真源码）做形态短路：首次某形态完整真跑（守卫短路 / KV 记账 / 覆盖 /
  CV7 挂点全部照旧），后续同形态直接返回捕获 output —— CPU 帧 ≈ 0，
  token/s 目标 30-100（受 IPC/KV 传输/调度其余部分约束）。

诚判据（2026-10-29 主人裁定）：
- P1 ✅：C13「执行次数与硬件一致」豁免为「CPU 帧次数与真机图化一致」。
- P2 ✅：覆盖证据以捕获次为准（与真机图化同构）。
- KV 链：传输记账在 fake_engine 传输层（batch_transfer_sync_read/write），
  不在 forward 内 ⟹ forward 短路不打断传输；KV 池块分配在引擎层照常；
  KV 内容半记账（物理稀疏）本就不关心 ⟹ 回放无需补内容写。
- 开关 MOCK_DECODE_GRAPH=1 才启用；默认 0 = 零行为变化。
"""

import os
import threading

_ENABLED = None


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get("MOCK_DECODE_GRAPH", "0") == "1"
    return _ENABLED


_LOCK = threading.Lock()
# 形态 key -> 已捕获 output 描述。
_ENTRIES: dict[tuple, "MockEntry"] = {}
_CAPTURE_DONE = False


class MockEntry:
    """一次捕获的产物：形态 key + 对应 output 的再造函数。"""

    __slots__ = ("key", "output_factory", "n_replays")

    def __init__(self, key: tuple, output_factory):
        self.key = key
        self.output_factory = output_factory
        self.n_replays = 0


def _shape_key(*a, **k) -> tuple:
    """从 execute_model 实参提取形态 key（同真机 batch_descriptor 口径）。

    取第一个 tensor 张量的 shape（= num_tokens/seq 特征），外加 kwargs 里
    常见形状标的（互操作保守：不匹配即视为新形态重新捕获）。"""
    shape = None
    for x in a:
        if hasattr(x, "shape"):
            shape = tuple(x.shape)
            break
    if shape is None:
        for x in k.values():
            if hasattr(x, "shape"):
                shape = tuple(x.shape)
                break
    extras = tuple(sorted(kv for kv, v in k.items() if isinstance(v, bool)))
    return (shape, extras)


class MockCapturedGraph:
    """execute_model 边界的捕获/回放器。

    用法（由 std_op_npu_guard 的 execute_model 包装调用）：
        cap = MockCapturedGraph.get()
        out = cap.dispatch(lambda: orig(self, *a, **k), a, k)
    首次某形态：真跑 orig，记 output 的再造描述 + 该次覆盖兜底。
    后续同形态：不调 orig，返回再造 output（CPU 帧 ≈ 0）。
    """

    _inst = None

    @classmethod
    def get(cls) -> "MockCapturedGraph":
        if cls._inst is None:
            cls._inst = MockCapturedGraph()
        return cls._inst

    def dispatch(self, run_fwd, a, k):
        global _CAPTURE_DONE
        en = enabled()
        if not en:
            return run_fwd()
        key = _shape_key(*a, **k)
        _glog(f"dispatch en={en} key={key} n_entries={len(_ENTRIES)}")
        with _LOCK:
            ent = _ENTRIES.get(key)
        if ent is None:
            out = run_fwd()  # 捕获：完整真跑（守卫/KV/覆盖/CV7 全部照旧）
            if out is None:
                return None  # 输出为 None 的形态不短路（保守，不缓存）
            with _LOCK:
                if key not in _ENTRIES:
                    _ENTRIES[key] = MockEntry(key, _make_factory(out))
            _CAPTURE_DONE = True
            return out
        # 回放：不重跑 forward，返回捕获 output 的再造。
        with _LOCK:
            ent.n_replays += 1
        _glog(f"replay key={key} n_replays={ent.n_replays}")
        if ent.output_factory is None:
            return run_fwd()  # 输出为 None 的形态不短路（保守）
        return ent.output_factory()


def _glog(msg: str) -> None:
    """图化诊断日志（MOCK_DECODE_GRAPH_LOG=1 才打；默认零开销）。"""
    if os.environ.get("MOCK_DECODE_GRAPH_LOG") == "1":
        print(f"[gcap] {msg}", flush=True)


def _make_factory(out):
    """把捕获 output 变成再造函数（同形零张量或嵌套 list/tuple 结构）。"""

    def _build(o):
        if isinstance(o, tuple):
            return tuple(_build(x) for x in o)
        if isinstance(o, list):
            return [_build(x) for x in o]
        if hasattr(o, "shape"):
            import torch

            return torch.zeros(tuple(o.shape), dtype=o.dtype, device=o.device)
        return o

    import functools

    return functools.partial(_build, out)


def reg() -> tuple[int, int]:
    """（诊断）当前捕获条目数 / 回放总数。"""
    with _LOCK:
        return len(_ENTRIES), sum(e.n_replays for e in _ENTRIES.values())
