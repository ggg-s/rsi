"""B3：``torch.npu`` 运行时 API（Stream / Event / Format / Graph / Device）。

状态必须真实（对齐 doc 37 §2 B3 + doc 35 CP8/CP16/CP54/CP57）：
- Event 惰性（只在 ``record()`` 置位）——防上层误判"已完成"
- Stream / Event 池 alloc/free 配平——CV4 账本（H5）依赖
- ``is_current_stream_capturing()`` 返 False——避免走 capture 分支（``prefetch.py:247``）
"""

from __future__ import annotations

import itertools
import os
import threading
from enum import IntEnum
from typing import Any

_handle_gen = itertools.count(1)
_LOCK = threading.Lock()


# ============================================================
# 运行时观测挂点（给加严层用）
# ============================================================
# ★依赖方向：**加严层 → mock**。mock 只提供挂点，不认识任何校验器。
#   历史教训：原先这里写 `from mock_validate import order_ok`，加严层改名后
#   导入失败被 `except ImportError: pass` 吞掉 ⟹ CV3 校验**静默失效**。
#   现统一走 `mock_hooks` 的具名槽位（见该模块文档）。
from mock_hooks import call as _hook_call  # noqa: E402
from mock_hooks import register as _hook_register  # noqa: E402


def register_runtime_hook(name: str, fn) -> None:
    """注册运行时观测钩子（委托给 :mod:`mock_hooks`）。

    Args:
        name: ``event_wait``（``FakeEvent.wait`` 触发）或 ``wait_event``
            （``FakeStream.wait_event`` 触发）。
        fn: 回调。**抛出的异常会向上传播** —— 加严校验器靠此报违例。
    """
    _hook_register(name, fn)


_CURRENT_DEVICE = 0

# ★★CP57（I3，2026-09-22）：FI-L2 "event/stream 池耗尽" 注入。
#
# **依据**：`docs/35` §8c.3 ——"句柄/fd 耗尽时 ``Stream()`` / ``Event()``
# 创建失败"，注入方式 = "注入 event 池上限 = N ↹ 超过时创建失败"。
#
# **双重用途**（设计文档明记）：
#   1. 测**业务侧应对**（vllm 创建 event 失败时自己怎么处理）
#   2. 验证 **CP8 event_pool 复用**是否真的省句柄（若池复用生效，
#      创建次数应远小于调用次数 ↹ 不会撞上限）
#
# **环境变量**：
#   - ``MOCK_INJECT_EVENT_POOL_MAX=N``：池上限（超过即创建失败）
#   - ``MOCK_INJECT_STREAM_POOL_MAX=N``：stream 池同上
#
# ★未设时**零行为**（§8c.1 契约 1）。

def _pool_limit_for(kind: str) -> int | None:
    """读某类资源的池上限（``None`` = 未设↹ 不注入）。"""
    import os

    raw = os.environ.get(f"MOCK_INJECT_{kind.upper()}_POOL_MAX")
    if raw in (None, ""):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _maybe_inject_pool_exhaust(kind: str, live: int) -> None:
    """池溢出时抛 ``RuntimeError``（模拟真机句柄/fd 耗尽）。

    Args:
        kind: ``"event"`` 或 ``"stream"``。
        live: 当前已活句柄数（含本次将创建的那个）。

    ★为何用 ``RuntimeError``：真 torch 创建硬件资源失败时抛
    ``RuntimeError``（非自定义异常）；业务侧 ``except`` 分支按这个类型写。
    """
    limit = _pool_limit_for(kind)
    if limit is None:
        return
    if live > limit:
        try:
            from mock_inject import faults  # type: ignore

            faults.log_injected(
                f"{kind}_pool_exhaust",
                f"创建第 {live} 个 {kind} 但池上限={limit} ↹ "
                f"抛 RuntimeError（模拟 fd/句柄耗尽）",
            )
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"NPU {kind} resource exhausted: "
            f"cannot create {kind} #{live} (pool limit {limit})"
        )


def _maybe_inject_event_pool_exhaust() -> None:
    """``FakeEvent`` 专用包装（实例尚未加入 ``_live`` ↹ 预估 +1）。"""
    _maybe_inject_pool_exhaust("event", len(FakeEvent._live) + 1)


class Format(IntEnum):
    """NPU storage format 枚举。

    ★真值照抄 ``huawei_runtime_ref/torch_npu/npu/_format.py``（真实 torch_npu 源码），
    非任意取值——``FRACTAL_NZ=29`` 被 ``fused_moe.py:129`` 等用于 ``npu_format_cast``。
    """

    UNDEFINED = -1
    NCHW = 0
    NHWC = 1
    ND = 2
    NC1HWC0 = 3
    FRACTAL_Z = 4
    NC1HWC0_C04 = 12
    HWCN = 16
    NDHWC = 27
    FRACTAL_NZ = 29
    NCDHW = 30
    NDC1HWC0 = 32
    FRACTAL_Z_3D = 33
    NC = 35
    NCL = 47
    FRACTAL_NZ_C0_16 = 50
    FRACTAL_NZ_C0_32 = 51
    FRACTAL_NZ_C0_2 = 52
    FRACTAL_NZ_C0_4 = 53
    FRACTAL_NZ_C0_8 = 54

    def __str__(self) -> str:
        return self.name


class FakeEvent:
    """假 Event。★惰性：``record()`` 前 ``query()`` 为 False。"""

    _live: set[int] = set()

    def __init__(self, enable_timing: bool = False, blocking: bool = False,
                 interprocess: bool = False) -> None:
        # ★CP57（I3，2026-09-22）：event 池耗尽注入（FI-L2）。
        #   `docs/35` §8c.3："注入 'event 池上限 = N' ↹ 超过时
        #   `torch.npu.Event()` 创建失败"。真机语义 = fd/句柄耗尽
        #   ↹ 创建报错（RuntimeError，与 torch 创建资源失败同形）。
        #   ★只模拟"硬件创建失败"，**不替业务决定如何回退**
        #   （§8c.1 契约 4）；业务侧 `except` 自己跑。
        _maybe_inject_event_pool_exhaust()
        with _LOCK:
            self._handle = next(_handle_gen)
            FakeEvent._live.add(self._handle)
        self._ready = False
        self.enable_timing = enable_timing
        self.blocking = blocking
        self.interprocess = interprocess

    def record(self, stream=None) -> None:
        self._ready = True
        # ★H4（阶段 5）：记下 record 发生在哪个 stream 上 ——
        #   `hardening.order_ok` 的"跨流 wait"判据**依据此值**
        #   （原实现忽略 `stream` 参数 ⟹ 该判据永远不生效，2026-09-19 修正）
        self._mock_recorded = True
        self._mock_stream = stream

    def wait(self, stream=None) -> None:
        # H4 CV3：校验事件依赖链（record→wait 顺序 + 跨流）。
        # ★挂点化：mock **不 import 加严层**，由加严层通过
        #   `register_runtime_hook("event_wait", fn)` 注册进来。
        #   依赖方向是 加严层 → mock；mock 不知道谁在观测它。
        _hook_call("event_wait", self, stream)

    def query(self) -> bool:
        # ★CP54（I4，2026-09-22）：FI-L3 "时序倒置 / 事件提前完成" 注入。
        #   `docs/35` §8c.4：注入"事件 **提前** 返回已完成（依赖的 stream
        #   其实没跑完）"。真机语义 = 事件状态机被破坏 ⟹ 上层以为依赖已了，
        #   读到未写完的 KV = **静默乱码**（本层要验的就是"校验器能否抓到"）。
        #
        #   ★两种 env 形态（可组合）：
        #     - `MOCK_INJECT_EVENT_EARLY=1`：**总是**提前返 True
        #     - `MOCK_INJECT_EVENT_EARLY_AT_CALL=N`：**第 N 次** query 返 True
        #
        #   注入命中的同时给事件打 `_injected_early=True` —— 这是 CV3
        #   (`hardening.order_ok`) 的**判据通道**（阶段 5 已备好该标志位，
        #   `hardening/__init__.py:670`；本注入器只需置位，**不改校验器一行**）。
        #
        #   ★契约 1：未设 env ⟹ 零行为（直接走原 `return self._ready`）。
        #   ★契约 4：只模拟"硬件报告了错误的完成状态"，**不替业务决定等待/放弃**。
        if self._maybe_inject_early():
            return True
        return self._ready

    # ★CP54 的注入判定（I4）。抽成方法便于单测与反证。
    def _maybe_inject_early(self) -> bool:
        """按 env 判定本次 `query()` 是否注入"提前完成"（并置标 CV3 判据）。"""
        import os

        raw_always = os.environ.get("MOCK_INJECT_EVENT_EARLY")
        raw_at = os.environ.get("MOCK_INJECT_EVENT_EARLY_AT_CALL")
        hit = False
        if raw_always not in (None, "") and str(raw_always).strip().lower() in (
            "1", "true", "yes", "on"
        ):
            hit = True
        elif raw_at not in (None, ""):
            try:
                at = int(raw_at)
            except ValueError:
                at = None
            if at is not None:
                self._inject_query_ticks = getattr(self, "_inject_query_ticks", 0) + 1
                if self._inject_query_ticks == at:
                    hit = True
                    # AT_CALL 语义：只命中一次（对齐 faults.tick 的"精确复现"）
                    os.environ.pop("MOCK_INJECT_EVENT_EARLY_AT_CALL", None)
        if hit:
            # ★关键：置 CV3 的判据标志（阶段 5 预置的注入通道）
            self._injected_early = True
            try:
                from mock_inject import faults  # type: ignore

                faults.log_injected(
                    "event_early",
                    f"Event #{getattr(self, '_handle', '?')} query 提前返 True"
                    "（依赖 stream 未完成 ⟹ 时序倒置，CV3 应报）",
                )
            except Exception:  # noqa: BLE001
                pass
        return hit

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, other) -> float:
        return 0.0  # mock：不测性能

    def __del__(self) -> None:
        try:  # 同 FakeStream.__del__：解释器退出阶段的 `__del__` 异常无法传播
            with _LOCK:
                FakeEvent._live.discard(self._handle)
        except Exception:  # noqa: BLE001
            pass


class FakeStream:
    """假 Stream。★alloc/free 配平（CV4 账本依赖）。"""

    _live: set[int] = set()

    def __init__(self, device=None, priority: int = 0) -> None:
        # ★CP57（I3）：stream 池同样支持池上限注入
        _maybe_inject_pool_exhaust("stream", len(FakeStream._live) + 1)
        with _LOCK:
            self._handle = next(_handle_gen)
            FakeStream._live.add(self._handle)
        self._events: list[FakeEvent] = []
        self.device = _CURRENT_DEVICE if device is None else device
        self.priority = priority

    def synchronize(self) -> None:
        return None

    def wait_stream(self, other) -> None:
        return None

    def wait_event(self, ev: FakeEvent) -> None:
        """``stream.wait_event(ev)``：让**本流**等待事件 ``ev``。

        ★★真语义辨析（2026-09-28，任务 #194 容器内实测暴露的 CV3 假阳性）：

        `torch.npu` 有**两个**不同 API，语义相反，**都合法**：

        | API | 含义 | 跨流是否合法 |
        |---|---|---|
        | ``ev.wait(stream)``  | 让 ``stream`` 等 ``ev``（显式指定目标流） | 需显式同步 ⟹ mock 判可疑（CV3 原判据） |
        | ``stream.wait_event(ev)`` | 让**本流**等 ``ev`` | ★**跨流正是其用途**（多流 overlap 的标准同步） |

        原实装把 ``wait_event`` 直接转成 ``ev.wait(self)`` ⟹ 凡 ``ev`` 在别的流
        record 即判「跨流 wait」违例。真源码 MoE 共享专家路径正是这么用的
        （``fused_moe_0_23_0.py:686`` 主流 ``record_event()`` → ``:575`` 在
        ``shared_experts_calculation_stream()`` 里 ``wait_event(...)``）⟹
        **合法路径被误报**（memory `mock_910b_mock_tests_must_span_real_contract`
        「假阳性比跳过更坏」）。★实测：开 MTP 后 D 侧 ``profile_run`` 即在此炸。

        ⟹ 修正：``wait_event`` **不走** ``ev.wait(stream)`` 的跨流判据，而是
        独立判「event 必须已 record」（未 record 的 wait 在注入 CP54 下才是违例，
        与 ``ev.wait`` 同口径）。
        """
        _hook_call("wait_event", ev, self)

    def query(self) -> bool:
        return True  # FI-L3 CP54 可篡改为 False

    def record_event(self, ev: FakeEvent | None = None) -> FakeEvent:
        ev = ev or FakeEvent()
        ev.record(self)
        self._events.append(ev)
        return ev

    @property
    def npu_stream(self) -> int:
        return int(self._handle)

    @property
    def cuda_stream(self) -> int:
        return int(self._handle)

    @property
    def device_index(self) -> int:
        return _device_index_of(self.device)

    @property
    def _as_parameter_(self) -> int:
        return int(self._handle)

    def __del__(self) -> None:
        # ★容错：解释器退出阶段 `_LOCK` / `_handle` 可能已被回收，
        #   而 `__del__` 里的异常**无法被捕获传播**（只会打 "Exception ignored"）
        #   ⟹ 静默跳过（2026-09-20 容器内实测到 "TypeError: 'NoneType' object
        #   does not support the context manager protocol" 噪声）
        try:
            with _LOCK:
                FakeStream._live.discard(self._handle)
        except Exception:  # noqa: BLE001
            pass


class _CurrentStream:
    """thread-local 当前流（多 worker 并发安全）。"""

    def __init__(self) -> None:
        self._tls = threading.local()

    def get(self) -> FakeStream:
        if not hasattr(self._tls, "s"):
            self._tls.s = FakeStream()
        return self._tls.s

    def set(self, s: FakeStream) -> None:
        self._tls.s = s


_CURRENT = _CurrentStream()


def current_stream(device=None) -> FakeStream:
    return _CURRENT.get()


def set_stream(s: FakeStream) -> None:
    _CURRENT.set(s)


class _StreamCtx:
    """``with torch.npu.stream(s):`` 上下文管理器。"""

    def __init__(self, s: FakeStream) -> None:
        self._s = s
        self._prev: FakeStream | None = None

    def __enter__(self) -> FakeStream:
        self._prev = _CURRENT.get()
        _CURRENT.set(self._s)
        return self._s

    def __exit__(self, *exc) -> None:
        if self._prev is not None:
            _CURRENT.set(self._prev)


def stream_ctx(s: FakeStream) -> _StreamCtx:
    return _StreamCtx(s)


def synchronize() -> None:
    return None


def _device_index_of(dev) -> int:
    """把 ``int`` / ``str`` / ``torch.device`` 统一解成逻辑设备索引。

    ★真契约（2026-09-19 阶段 6 亲验）：真源码会传**三种形态**——
    ``vllm_ascend/simple_kv_offload/copy_backend.py:108`` 传的是
    ``torch.device``（``torch.npu.set_device(self._device)``），
    而原实装只写 ``int(dev)`` ⟹ 对 ``torch.device`` 直接 ``TypeError``，
    真线程一启动就死（SC3/SC8 的真链条因此断在第一步）。
    真机 ``torch.npu.set_device`` 三种都收，故此处必须同样兼容。
    """
    import torch

    try:
        if isinstance(dev, (int,)):
            return int(dev)
        if isinstance(dev, str):
            # "npu:3" / "3" / "npu"
            return int(dev.split(":")[1]) if ":" in dev else 0
        if isinstance(dev, torch.device):
            return dev.index if dev.index is not None else 0
    except (TypeError, ValueError, IndexError):
        pass
    return 0


def set_device(dev) -> None:
    global _CURRENT_DEVICE
    _CURRENT_DEVICE = _device_index_of(dev)


class NPUGraph:
    """ACL 图（对齐真 ``torch.npu.NPUGraph``）。

    ★真契约（亲验 `vllm_ascend/compilation/acl_graph.py`）：
    - `:170` ``aclgraph = torch.npu.NPUGraph()`` —— 无参构造
    - `:57` 类型注解 ``aclgraph: torch.npu.NPUGraph | None`` —— **类对象本身**可被引用
    - `:192` ``with torch.npu.graph(aclgraph, pool=self.graph_pool):`` —— 作上下文参数
    - `:257` ``entry.aclgraph.replay()`` —— 无参 replay
    """

    def __init__(self, *args, **kwargs) -> None:
        self.captured = False
        self.pool = None

    def replay(self, *args, **kwargs) -> None:
        return None

    def reset(self, *args, **kwargs) -> None:
        return None

    def pool(self, *args, **kwargs) -> None:  # pragma: no cover - 真 torch 有同名方法
        return None


class ExternalEvent:
    """ACL 外部事件（对齐真 ``torch.npu.ExternalEvent``）。

    ★真契约（亲验 `vllm_ascend/attention/mla_v1.py:1540-1543`）：
    ``event = torch.npu.ExternalEvent()`` → ``event.wait(stream)``
    → ``event.reset(stream)``；另有 `:896` ``event.record(update_stream)``。
    `attention_v1.py` / `mm_encoder_attention.py` 同款用法（共 5+ 处）。
    """

    def __init__(self, *args, **kwargs) -> None:
        self._recorded = False

    def wait(self, stream=None) -> None:
        return None

    def record(self, stream=None) -> None:
        self._recorded = True

    def reset(self, stream=None) -> None:
        self._recorded = False

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


class _GraphCtx:
    """``with torch.npu.graph(g, pool=...)`` 的上下文管理器（mock 直通）。"""

    def __init__(self, graph=None, *args, **kwargs) -> None:
        self._graph = graph

    def __enter__(self):
        if self._graph is not None:
            self._graph.captured = True
        return self._graph

    def __exit__(self, *exc) -> None:
        return None


def graph(graph=None, *args, **kwargs) -> _GraphCtx:
    """返回图捕获上下文（对齐真 ``torch.npu.graph`` 的 ``with`` 用法）。"""
    return _GraphCtx(graph, *args, **kwargs)


def graph_pool_handle(*args, **kwargs):
    """图内存池句柄（不透明对象；mock 下仅需可传递）。

    ★真契约：`vllm/platforms/interface.py:914` 把它存进
    ``Platform._global_graph_pool`` 并经 ``current_platform.get_global_graph_pool()``
    取回（`acl_graph.py:112`），随后作为 ``torch.npu.graph(..., pool=...)`` 的实参
    ⟹ 只需**同一对象可往返**，不需有宿主侧语义。
    """
    return object()


def graph_task_group_begin(stream=None) -> None:
    """开始一个图任务组（真契约：`mla_v1.py:1585` / `attention_v1.py:957`）。"""
    return None


def graph_task_group_end(stream=None):
    """结束图任务组并返回 handle（真契约：`mla_v1.py:1589` 接收其返回值）。"""
    return object()


def graph_task_update_begin(stream=None, handle=None) -> None:
    """开始更新图任务（真契约：`mla_v1.py:873` 传 ``(update_stream, handle)``）。"""
    return None


def graph_task_update_end(stream=None) -> None:
    """结束图任务更新（真契约：`mla_v1.py:894`）。"""
    return None


def is_current_stream_capturing() -> bool:
    """当前流是否在捕获中。mock 恒 False（无真图捕获）。

    ★注意：`vllm_ascend/platform.py` 已把 breakable cudagraph 强制关闭
    （启动日志 "Breakable cudagraph is force disabled on Ascend"），
    此处返 False 与之一致。
    """
    return False


class _DeviceCtx:
    """``with torch.npu.device(idx):`` 的上下文管理器。

    ★真契约（亲验 `distributed/device_communicators/pyhccl.py:118-120` 注释
    "``torch.npu.device`` is a context manager that changes the [...]"，
    以及 `ops/triton/kda/utils.py:90` ``ctx = torch.npu.device(...)``）：
    既可作 ``with`` 使用，也可被赋给变量后当上下文对象用。
    """

    def __init__(self, dev=None) -> None:
        self._dev = dev

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


ns_device = _DeviceCtx  # 供 ns 直接引用（保持 `torch.npu.device(idx)` 可调用）


class _NpuConfig:
    """``torch.npu.config`` 命名空间（★真契约：`model_runner_v1.py:201`
    **模块级** ``torch.npu.config.allow_internal_format = True``
    ⟹ 取不到 ``config`` 即 import 期 AttributeError）。

    真 torch_npu 的 ``config`` 是 option-holder，属性可读可写；mock 下用
    普通对象承接任意属性赋值/读取即可（不参与任何硬件语义）。
    """

    def __init__(self) -> None:
        self.allow_internal_format = False
        self.allow_hf32 = False
        self.aclnn_check = False
        self.enable_2d_workaround = False

    def __getattr__(self, name):
        # 未显式声明的属性：返 None（真 torch_npu 亦为松散 option holder）
        return None


class _TorchNpuMemoryNS:
    """``torch.npu.memory`` 子命名空间（ACL 内存池 / 快照）。

    ★真契约用点（亲验）：
    - `device_allocator/camem.py:96,98,108,109`
      （``NPUPluggableAllocator`` / ``MemPool`` / ``use_mem_pool``）
    - `model_loader/rfork/transfer_backend.py:318` `memory_snapshot()`

    ★本类**不保证**功能可用：DSV4 默认配置（`--enforce-eager`、
    `--kv-transfer-config MooncakeHybridConnector`）不走 camem/rfork 路径
    ⟹ 此处只提供**符号存在性**避免 import 期 AttributeError；
    真走到这些路径时会显式 raise（不静默给错值）。
    """

    class NPUPluggableAllocator:  # noqa: N801 - 对齐真类名
        def __init__(self, *a, **k) -> None:
            raise NotImplementedError(
                "mock 未实现 torch.npu.memory.NPUPluggableAllocator（camem 路径）"
            )

    class MemPool:  # noqa: N801 - 对齐真类名
        def __init__(self, *a, **k) -> None:
            raise NotImplementedError("mock 未实现 torch.npu.memory.MemPool（camem 路径）")

    @staticmethod
    def use_mem_pool(*a, **k):
        raise NotImplementedError("mock 未实现 torch.npu.memory.use_mem_pool（camem 路径）")

    @staticmethod
    def memory_snapshot(*a, **k):
        raise NotImplementedError("mock 未实现 torch.npu.memory.memory_snapshot（rfork 路径）")


def default_stream(device=None) -> FakeStream:
    """返回默认流（★真契约：`model_runner_v1.py:5193` 等 3 处
    ``torch.cuda.default_stream = torch.npu.default_stream`` ⟹ **取属性即须成功**）。"""
    return _DEFAULT_STREAM


_DEFAULT_STREAM = FakeStream()


def resolve_soc_profile() -> dict[str, Any]:
    """根据 ``MOCK_SOC_VERSION`` 解析目标芯片档位（默认 910B/A2，支持一键切 910C/A3）。

    支持取值（大小写不敏感）：
    - 未设置 / ``910b`` / ``a2`` / ``Ascend910B*``：910B 档（soc_version=220, 默认 8 卡）
    - ``910c`` / ``a3`` / ``Ascend910_93*`` / ``Ascend910C*``：910C 档（soc_version=250, 默认 16 卡）
    """
    raw = os.environ.get("MOCK_SOC_VERSION", "").strip()
    low = raw.lower()
    if low in ("910c", "a3") or low.startswith(("ascend910_93", "ascend910c", "910_93")):
        soc_name = raw if raw.startswith("Ascend") else "Ascend910_9391"
        return {
            "family": "910C",
            "soc_name": soc_name,
            "device_name": soc_name,
            "soc_version": 250,
            "default_device_count": 16,
            "num_aicore": 24,
            "num_vectorcore": 48,
        }
    if raw.startswith("Ascend"):
        return {
            "family": "910B",
            "soc_name": raw,
            "device_name": raw,
            "soc_version": 220,
            "default_device_count": 8,
            "num_aicore": 24,
            "num_vectorcore": 48,
        }
    return {
        "family": "910B",
        "soc_name": "Ascend910B4",
        "device_name": "Mock-910B",
        "soc_version": 220,
        "default_device_count": 8,
        "num_aicore": 24,
        "num_vectorcore": 48,
    }


class DeviceProperties:
    """设备属性（值与 B4 水位一致，由 memory_watermark 覆盖 total_memory）。"""

    name = "Mock-910B"
    total_memory = 64 * 2**30
    multi_processor_count = 0  # mock 无物理 AI Core
    major = 8
    minor = 0

    def __init__(self) -> None:
        self.name = resolve_soc_profile()["device_name"]


def get_device_name(dev=None) -> str:
    return resolve_soc_profile()["device_name"]


def get_soc_version() -> int:
    """★必须返回 **int**（910B=220, 910C/A3=250；源码 ``utils.py:851`` 做数值比较）。"""
    return int(resolve_soc_profile()["soc_version"])


def npu_synchronize() -> None:
    return None


class _DefaultGeneratorsProxy:
    """Lazy per-device CPU ``torch.Generator`` proxy for v0.30 ``torch.npu.default_generators[idx]``."""

    def __init__(self) -> None:
        self._gens: dict[int, Any] = {}

    def __getitem__(self, idx: int):
        import torch

        key = int(idx)
        gen = self._gens.get(key)
        if gen is None:
            gen = torch.Generator(device="cpu")
            self._gens[key] = gen
        return gen

    def __len__(self) -> int:
        return int(resolve_soc_profile()["default_device_count"])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


default_generators = _DefaultGeneratorsProxy()


def make_generator(device=None):
    """v0.30 ``torch.npu.Generator(device=...)`` -> backed by CPU ``torch.Generator``."""
    import torch

    return torch.Generator(device="cpu")


def manual_seed(seed: int) -> None:
    for g in list(default_generators._gens.values()):
        g.manual_seed(int(seed))