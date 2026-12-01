"""阶段 3 / R4：``torch.accelerator`` 最小面 shim（torch 2.6+ API 回填）。

**背景（阶段 2 发现的 R4 缺口）**：真 vllm-ascend 假设 ``torch>=2.6``，其中
``torch.accelerator`` 是新引入的设备无关命名空间。mock 用的 torch **2.5.1 无此 API**
（亲验 ``hasattr(torch, "accelerator") is False``）→ 真源码一碰即 ``AttributeError``。

真源码用法清单（一手 grep ``vllm_ascend_src/``，2026-09-18）:

| 方法 | 真源码位置 | mock 实现 |
|---|---|---|
| ``current_device_index()`` | ``npu_ipc_engine.py:93`` / ``hccl_engine.py:153,312`` | 返 ``torch.npu.current_device()``（=0） |
| ``set_device_index(dev)`` | ``examples/rl/rlhf_http_*.py`` | 转 ``torch.npu.set_device`` |
| ``empty_cache()`` | **vllm 核心** ``utils/mem_utils.py:247,261`` 等 4 处 | 转 ``torch.npu.empty_cache`` |
| ``memory_stats()`` | ``patch_torch_accelerator.py:14`` 赋值 | 转 ``torch.npu.memory_stats`` |
| ``memory_reserved()`` | ``patch_torch_accelerator.py:15`` 赋值 | 转 ``torch.npu.memory_reserved`` |
| ``reset_peak_memory_stats()`` | ``patch_torch_accelerator.py:16`` 赋值 | 转 ``torch.npu.reset_peak_memory_stats`` |

★上表 4 项**全部**由 shim 自带实现（不只依赖 vllm-ascend patch 的赋值）——
因真 **vllm 核心**也会直接调（尤其 ``empty_cache``），若调用早于 patch 则
缺方法即 ``AttributeError``（2026-09-18 验证代理指出的脆弱性，已加固）。
| ``synchronize()`` | ``tests/.../test_postprocess_mamba.py`` | 转 ``torch.npu.synchronize`` |

★注意 vllm-ascend 自己会往 ``torch.accelerator`` **赋值**（``patch_torch_accelerator.py``
的 4 个 ``=`` 语句）——故本 shim 造的对象必须是**可写属性的普通对象**（不能是
``ModuleType`` 的只读代理），否则真源码那句赋值会失败。
"""

from __future__ import annotations

from typing import Any

__all__ = ["install", "is_installed"]

_INSTALLED = False
_ACCEL: Any = None


class _AcceleratorNamespace:
    """``torch.accelerator`` 的 mock 实现：把调用转给 ``torch.npu.*``。

    普通类实例（非 ModuleType）：允许 vllm-ascend 的
    ``torch.accelerator.memory_stats = torch.npu.memory_stats`` 这类赋值生效。
    """

    def current_device_index(self) -> int:
        """当前逻辑设备索引（真源码用它推 UUID / 选 device）。"""
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "current_device"):
                return int(npu.current_device())
        except Exception:
            pass
        return 0

    def set_device_index(self, device_index: int) -> None:
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "set_device"):
                npu.set_device(device_index)
        except Exception:
            pass

    def current_device(self) -> Any:
        """返回当前 ``torch.device``（部分上游代码用此形态）。"""
        import torch

        return torch.device("npu", self.current_device_index())

    def device_count(self) -> int:
        # ★B12（2026-10-10 v0.30）：与 torch.npu.device_count 同口径
        #   （ASCEND_RT_VISIBLE_DEVICES / MOCK_NPU_COUNT / 缺省 8）。v0.30 worker
        #   的 `assert local_rank < device_count` 要求 ≥ TP 大小 ⟹ 不能再固定 1。
        from .npu_namespace import device_count as _dc

        return _dc()

    def is_available(self) -> bool:
        return True

    def synchronize(self, device_index: Any = None) -> None:
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "synchronize"):
                npu.synchronize()
        except Exception:
            pass

    def current_stream(self, device_index: Any = None) -> Any:
        """返回当前 stream（PyTorch 2.6+/2.10 Dynamo ``SymbolicStreamState`` 初始化必调）。"""
        try:
            import torch

            stream_cls = getattr(torch, "Stream", None)
            if stream_cls is not None:
                return stream_cls(device="cpu")
            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "current_stream"):
                return npu.current_stream()
        except Exception:
            pass
        return None

    def set_stream(self, stream: Any) -> None:
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "set_stream"):
                npu.set_stream(stream)
        except Exception:
            pass

    def empty_cache(self) -> None:
        """清缓存转 ``torch.npu.empty_cache``。

        ★本方法**必须**在 shim 内自带（不只依赖 vllm-ascend patch 的赋值）：
        真 **vllm 核心**（非 vllm-ascend）也直接调它 ——
        ``vllm/utils/mem_utils.py:247,261``、``model_executor/layers/fused_moe/
        unquantized_fused_moe_method.py:153``、``model_executor/layers/mamba/
        mamba_mixer2.py:667``（亲验 grep，2026-09-18）。
        ``patch_torch_accelerator.py:8`` 虽会自动赋值（``patch/platform/__init__.py:43``
        确保其被 import），但**若调用早于该 patch**，缺本方法即 ``AttributeError``。
        """
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "empty_cache"):
                npu.empty_cache()
        except Exception:
            pass

    def memory_stats(self, device_index: Any = None) -> dict:
        """显存统计（转 ``torch.npu.memory_stats``）。"""
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "memory_stats"):
                return npu.memory_stats()
        except Exception:
            pass
        return {}

    def memory_reserved(self, device_index: Any = None) -> int:
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "memory_reserved"):
                return int(npu.memory_reserved())
        except Exception:
            pass
        return 0

    def reset_peak_memory_stats(self, device_index: Any = None) -> None:
        try:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "reset_peak_memory_stats"):
                npu.reset_peak_memory_stats()
        except Exception:
            pass


def _probe_raises(fn) -> bool:
    """调用 ``fn``，抛异常则返回 True（用最小代价探"这个方法在当前构建下能不能用"）。"""
    try:
        fn()
    except Exception:
        return True
    return False


def _patch_broken_methods(accel) -> None:
    """真 ``torch.accelerator`` 在场时，只**点补**在当前构建下失效的方法。

    ★为什么不整个顶掉：真 ``torch.accelerator`` 是 torch 内部依赖的公共面——
    ``torch/_dynamo/variables/torch.py:151`` 就取 ``torch.accelerator.current_accelerator``；
    用 mock 顶掉会让这类**真 torch 内部调用**全部 AttributeError。
    故只替换坏掉的那几个方法，其余真实现原样保留。

    ★本环境实测（2026-09-20，容器 torch 2.10.0+cpu）：
    ``current_device_index()`` 抛
    ``RuntimeError: PyTorch is not linked with support for npu devices``
    （内部走 ``torch._C._accelerator_getDeviceIndex()``）；
    本机 torch 2.5.1 **无** ``torch.accelerator`` ⟹ 老判据 ``hasattr`` 恰好在 2.5 上对、
    在 2.10+cpu 上错，属跨环境部署才暴露的真缺陷。
    """
    shim = _AcceleratorNamespace()
    # ★无参方法直接试调探测（`--` 后不带实参）：
    #   `empty_cache` 在 CPU-only torch 上抛
    #   `RuntimeError: Allocator for npu is not a DeviceAllocator`（真源码
    #   `torch/accelerator/memory.py:29` 走 `_C._accelerator_isAllocatorInitialized`），
    #   只做 `hasattr` 判断会漏（2026-09-20 容器内实测）。
    no_arg = ("current_device_index", "current_device", "device_count",
              "is_available", "synchronize", "current_stream", "memory_stats",
              "memory_reserved", "reset_peak_memory_stats", "empty_cache")
    for name in no_arg:
        fn = getattr(accel, name, None)
        if fn is None or _probe_raises(fn):
            setattr(accel, name, getattr(shim, name, fn))
            if name == "current_stream":
                accel.set_stream = shim.set_stream
    set_device_index = getattr(accel, "set_device_index", None)
    if set_device_index is None:
        accel.set_device_index = shim.set_device_index


def install() -> None:
    """装 ``torch.accelerator`` 最小面（幂等；torch 缺失时静默跳过）。

    ★三种情形：
    1. torch **无** ``accelerator``（本机 2.5.1）→ 整个补 mock namespace；
    2. torch **有** ``accelerator`` 且可用（真 NPU 环境）→ 不碰，真实现优先；
    3. torch **有**但个别方法在当前构建下失效（CPU-only 2.10）→
       **保留真 namespace**，只点补坏掉的方法（见 ``_patch_broken_methods``）。
    """
    global _INSTALLED, _ACCEL
    if _INSTALLED:
        return
    try:
        import torch
    except ImportError:
        return
    accel = getattr(torch, "accelerator", None)
    if accel is None:
        _ACCEL = _AcceleratorNamespace()
        torch.accelerator = _ACCEL
    else:
        _patch_broken_methods(accel)
        _ACCEL = accel
    _patch_get_accelerator(torch)
    _INSTALLED = True


def _patch_get_accelerator(torch_mod) -> None:
    """遮蔽 ``torch._C._get_accelerator()``（F9）。

    ★为什么需要：`torch/distributed/distributed_c10d.py:4944`
    的 ``barrier()`` **无条件**先调 ``torch._C._get_accelerator()``
    （在判断 ``device.type == "cpu"`` **之前**）。该 C 函数内部直查
    ``PrivateUse1HooksInterface``，而 mock 环境未注册该 interface ⟹
    ``RuntimeError: Please register PrivateUse1HooksInterface by
    `RegisterPrivateUse1HooksInterface` first.``（容器内实测）。

    ★为什么返 **cpu** 而非 npu：
    mock 的张量**实际落在 cpu**（阶段 3 已知事实：
    ``torch.empty(2, device="npu").device.type == "cpu"``）⟹ 返 cpu 与
    张量真实设备**一致**，使 barrier 走
    ``opts.device = torch.device("cpu")`` 分支（该分支本就是 torch 为
    "无加速器"场景设计的）。
    真机上 `parallel_state.py:1152` 用的也是 ``self.cpu_group`` ⟹ 语义吻合。

    ★可行依据（已实测）：``torch._C._get_accelerator`` 虽为 pybind
    builtin，但作为**模块属性可被 Python 赋值覆盖**
    （2026-09-20 容器内实测：赋值后调用返回 ``cpu``）。
    ★仅当当前 C 实现确实抛错时才遮蔽（真 NPU 环境不碰，保持真值）。
    """
    c = getattr(torch_mod, "_C", None)
    orig = getattr(c, "_get_accelerator", None) if c is not None else None
    if orig is None:
        return
    try:  # 真实现可用 ⟹ 不动（真 NPU 环境）
        orig()
        return
    except Exception:
        pass

    def _mock_get_accelerator(check=None):
        return torch_mod.device("cpu")

    try:
        c._get_accelerator = _mock_get_accelerator
    except Exception:  # pragma: no cover - 只读扩展模块的极端情形
        pass


def is_installed() -> bool:
    return _INSTALLED