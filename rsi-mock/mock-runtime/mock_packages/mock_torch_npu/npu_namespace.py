"""B2：``torch.npu.*` 命名空间注入（33 符号，step 2.3）。

此时真 ``torch`` 已就绪（``patch_torch`` 在 bootstrap 步 2.3 调），需真 torch 对象
构造 ``Stream``/``Event`` 等。
"""

from __future__ import annotations

import os
from types import ModuleType

from . import memory_watermark as _mem
from . import npu_runtime as _rt

_NS: ModuleType | None = None


def device_count() -> int:
    """mock 可见 NPU 设备数（★B12，2026-10-10 v0.30 适配）。

    ## 为什么要可配置（而非固定 1）

    v0.30 的 `vllm_ascend/worker/worker.py:426` 新增断言
    ``assert self.local_rank < visible_device_count``，其中
    ``visible_device_count = torch.npu.device_count()``。**TP=N 时 local_rank
    取 0..N-1** ⟹ 固定返 1 会在 TP≥2 的 **worker 1** 上直接
    ``AssertionError: DP adjusted local rank 1 is out of bounds for 1 devices.``
    ⟹ EngineCore 起不来（v0.23 无此断言 ⟹ 当初固定 1 未暴露）。

    ## 取值口径（贴近真机，不臆造）

    与真 CANN 一致，按下列优先级：
    1. ``ASCEND_RT_VISIBLE_DEVICES``（真 CANN 标准环境变量；v0.30
       `platform.py:95` 的 ``device_control_env_var``）—— 逗号分隔的物理 id
       列表，其**元素个数**即可见设备数；
    2. ``MOCK_NPU_COUNT``（mock 专用显式覆盖，便于单测/非常规拓扑）；
    3. 缺省 **8**（昇腾 910B 单节点 8 卡的常规形态；≥ 常见 TP 值）。

    ★语义边界：本函数只回答"有几张卡"，不映射物理资源（对齐 C10）；
    mock 不做真硬件占位，故返回大于实际用量不会真占内存。
    """
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None and visible.strip() != "":
        return len([x for x in visible.split(",") if x.strip() != ""])
    raw = os.environ.get("MOCK_NPU_COUNT")
    if raw is not None and raw.strip() != "":
        try:
            n = int(raw)
            if n > 0:
                return n
        except ValueError:
            pass
    from .npu_runtime import resolve_soc_profile

    return int(resolve_soc_profile()["default_device_count"])


def device_count_per_node() -> int:
    """单节点设备数（真实单节点形态下 == :func:`device_count`）。

    真 CANN 多机时二者可不同；mock 只做单节点形态 ⟹ 取同一口径。
    """
    return device_count()


def build(mem_gb: float | None = None) -> ModuleType:
    """构造 ``torch.npu`` 命名空间模块（不注入，便于测试）。"""
    _mem.configure(mem_gb)

    ns = ModuleType("torch.npu")
    ns.__spec__ = None

    # --- 流 / 事件 ---
    ns.current_stream = _rt.current_stream
    ns.set_stream = _rt.set_stream
    ns.synchronize = _rt.npu_synchronize
    ns.stream = _rt.stream_ctx
    ns.Stream = _rt.FakeStream
    ns.Event = _rt.FakeEvent

    # --- 设备 ---
    ns.set_device = _rt.set_device
    ns.current_device = lambda: 0
    ns.device_count = device_count
    ns.device_count_per_node = device_count_per_node
    ns.get_device_name = _rt.get_device_name
    ns.get_device_properties = lambda dev=None: _rt.DeviceProperties()
    ns.get_device_capability = lambda dev=None: (8, 0)
    ns.can_device_access_peer = lambda a, b: True
    ns.exchange_device = lambda *a, **k: None

    # --- soc / 编译模式 ---
    ns.get_soc_version = _rt.get_soc_version          # ★int 220
    ns.set_compile_mode = lambda mode: None
    ns.get_amp_supported_dtype = lambda: []
    ns.is_available = lambda: True
    ns.is_initialized = lambda: True
    ns.init = lambda *a, **k: None
    ns.manual_seed = _rt.manual_seed
    ns.manual_seed_all = _rt.manual_seed
    ns.Generator = _rt.make_generator
    ns.default_generators = _rt.default_generators

    # --- format（真值枚举）---
    ns.Format = _rt.Format
    ns.npu_format_cast = _make_format_cast()
    ns.lightning_indexer = _stub("lightning_indexer")

    # --- 显存水位记账（B4）---
    ns.memory_allocated = _mem.memory_allocated
    ns.max_memory_allocated = _mem.max_memory_allocated
    ns.memory_reserved = _mem.memory_reserved
    ns.max_memory_reserved = _mem.max_memory_reserved
    ns.mem_get_info = _mem.mem_get_info
    ns.empty_cache = _mem.empty_cache
    # ★memory_stats / reset_peak_memory_stats：`vllm_ascend/patch/platform/
    #   patch_torch_accelerator.py:14,16` 会**直接赋值**到 torch.accelerator
    #   ⟹ 取属性即 AttributeError（本机无 vllm_ascend 真包 ⟹ 该行永不执行 ⟹ 不外显）
    ns.memory_stats = _mem.memory_stats
    ns.reset_peak_memory_stats = _mem.reset_peak_memory_stats
    ns.set_per_process_memory_fraction = _mem.set_per_process_memory_fraction

    # --- caching allocator（真 torch 的 C 侧入口，mock 为记账 + 直通 malloc）---
    # 上层 device_allocator 用它拿 ptr；此处让 Python 侧走真 torch 分配（占 CPU RAM）
    ns.caching_allocator_alloc = _make_caching_alloc()
    ns.caching_allocator_delete = _make_caching_delete()

    # --- graph（ACL 图族）★真契约来源见 npu_runtime 各符号 docstring ---
    ns.is_current_stream_capturing = _rt.is_current_stream_capturing
    ns.NPUGraph = _rt.NPUGraph
    ns.ExternalEvent = _rt.ExternalEvent
    ns.graph = _rt.graph
    ns.graph_pool_handle = _rt.graph_pool_handle
    ns.graph_task_group_begin = _rt.graph_task_group_begin
    ns.graph_task_group_end = _rt.graph_task_group_end
    ns.graph_task_update_begin = _rt.graph_task_update_begin
    ns.graph_task_update_end = _rt.graph_task_update_end

    # --- 补齐 import 期即被取的符号（★真契约见 npu_runtime 各 docstring）---
    #   `model_runner_v1.py:201` **模块级** `torch.npu.config.allow_internal_format`
    #   `model_runner_v1.py:5193` 等 3 处 `torch.cuda.default_stream = torch.npu.default_stream`
    #   `pyhccl.py:120` / triton utils `with torch.npu.device(...)`
    ns.config = _rt._NpuConfig()
    ns.default_stream = _rt.default_stream
    ns.device = _rt._DeviceCtx
    ns.memory = _rt._TorchNpuMemoryNS()

    global _NS
    _NS = ns
    return ns


def _stub(name: str):
    from unittest.mock import MagicMock

    return MagicMock(name=f"torch.npu.{name}")


def _make_format_cast():
    """``npu_format_cast(tensor, format)``：mock 直通返回原张量（不真做格式转换）。"""

    def npu_format_cast(tensor, fmt):
        try:
            _mem.record_alloc(0)  # 触发阈值检查但不占字节（保语义）
        except RuntimeError:
            pass
        return tensor

    return npu_format_cast


def _make_caching_alloc():
    """``caching_allocator_alloc(size)``：mock 走真 torch 分配（占 CPU RAM）。"""

    def caching_allocator_alloc(size: int, device=None, stream=None) -> int:
        import torch

        _mem.record_alloc(int(size))
        buf = torch.empty(int(size), dtype=torch.uint8)
        return buf.data_ptr()

    return caching_allocator_alloc


def _make_caching_delete():
    """``caching_allocator_delete(ptr)``：mock 记账释放（真 free 由 torch GC 管）。"""

    def caching_allocator_delete(ptr) -> None:
        _mem.record_free(0)

    return caching_allocator_delete


def get_namespace() -> ModuleType:
    if _NS is None:
        raise RuntimeError("torch.npu 命名空间未构造；请先调用 build()")
    return _NS