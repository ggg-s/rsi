"""阶段 3 / A2：PrivateUse1 后端挂钩（解 R1/R2 头号阻塞项）。

**背景（阶段 2 遗留，memory ``mock_910b_stage3_privateuse1_backend_gap``）**：
``_C_ascend`` 的 45 个 op 按 ``dispatch_key="PrivateUse1"`` 注册（贴真，取自
``vllm.platforms.current_platform.dispatch_key``），但 mock 环境里
``torch.empty(...)`` 产出的是 **CPU 张量**（dispatch key = CPU）
→ 真调用必 ``NotImplementedError: Could not run '_C_ascend::swap_blocks'
with arguments from the 'CPU' backend``。

**本模块的职责（A2 路线，主人 2026-09-18 裁定）**：

1. **让 ``device="npu"`` 张量真能造**：在 ``PrivateUse1`` dispatch key 上注册
   ``aten::empty.memory_format``，内部返回 **CPU 张量承载数据**（对齐 C10 决议：
   显存是纯逻辑记账值，不映射物理内存）。
   ⟹ 不改 torch、不写 C++ 扩展即可让 ``torch.empty(4, device="npu")`` 成功。

2. **让 45 个 op 在 mock 内可调**（:func:`register_dual_key`）：
   op **保持** ``PrivateUse1`` 注册（**贴真**——真环境 dispatch 行为逐字一致），
   **额外**在 ``CPU`` 上注册**同一实现**。这样：
   - 真环境（张量真为 npu）→ 走 PrivateUse1 实现 ✅
   - mock 环境（张量是 CPU）→ 走 CPU 实现 ✅
   两处实现**同一函数对象**，不存在 ``if is_mock`` 分支（合规方案 B）。

**为什么不用 ``CompositeExplicitAutograd``**：它虽能一次覆盖所有 backend，但会让
mock 的 op **脱离 PrivateUse1 注册表** → 与真环境 dispatch 行为不一致（磷违背
"接口契约层一致"决议）。双 key 注册保留 PrivateUse1 注册，更贴真。

**★纯 Python 的硬边界（亲验 2026-09-18）**：
torch 2.5.1 的 Linux wheel **未编译 PrivateUse1 storage 后端**——
``ctypes`` 调 libtorch_cpu.so 的 ``at::isPrivateUse1HooksRegistered()`` 返 **False**，
``torch.UntypedStorage(16, device='npu')`` 报
``RuntimeError: PyTorch is not linked with support for npu devices``。
⟹ ``device="npu"`` 张量的 **device.type 仍是 ``cpu``**（数据落 host 内存），
真正的 ``device.type == 'npu'`` 需路线 A1（自编译 C++ 扩展注册
``PrivateUse1HooksInterface``）或 A3（Tensor subclass + ``__torch_dispatch__``）。
本模块只保证：**张量可造 + op 可调 + dispatch key 一致**。
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any, Callable
import os

__all__ = ["install", "register_dual_key", "is_installed", "backend_module"]

# --- aten 基础 kernel：让 device="npu" 张量可造 ---

# ★只需 ``empty.memory_format`` 一项：返回真 CPU 张量后，后续
# ``fill_``/``view``/``clone``/``to``/算术 等全部自然走 CPU kernel（亲验 2026-09-18）。
_ATEN_KERNELS: dict[str, Callable] = {}

_LIB: Any = None          # aten IMPL Library（★全局持有防 GC 撤销）
_REGISTERED: bool = False
_BACKEND_MOD: ModuleType | None = None


def _empty_memory_format(size, dtype=None, layout=None, device=None,
                         pin_memory=None, memory_format=None):
    """``aten::empty.memory_format`` 的 mock 实现：造 CPU 张量承载 npu 数据。

    真环境此 kernel 由 torch_npu 的 C++ 扩展提供（分配 HBM）；
    mock 环境返回 **CPU 张量**（host 内存），对齐 C10「显存是逻辑记账值」决议。
    """
    import torch

    kw: dict[str, Any] = {"device": "cpu"}
    if dtype is not None:
        kw["dtype"] = dtype
    if memory_format is not None:
        kw["memory_format"] = memory_format
    return torch.empty(size, **kw)


def _empty_strided(size, stride, dtype=None, layout=None, device=None,
                   pin_memory=None):
    """``aten::empty_strided`` 的 mock 实现：造 CPU 张量承载 npu 数据。

    ★为什么必须补这一项（2026-09-18 验证代理发现计数缺口 + 主代理实测确认）：
    ``torch.zeros_like/ones_like/empty_like/randn_like(..., device="npu")`` 走
    **``aten::empty_strided``**（非 ``empty.memory_format``）→ 未注册时报
    ``NotImplementedError: Could not run 'aten::empty_strided' with arguments
    from the 'npu' backend``。真源码该形态 1 处
    （``patch/worker/patch_v2/patch_uva.py:135``）。
    """
    import torch

    kw: dict[str, Any] = {"device": "cpu"}
    if dtype is not None:
        kw["dtype"] = dtype
    return torch.empty_strided(size, stride, **kw)


_ATEN_KERNELS["empty.memory_format"] = _empty_memory_format
_ATEN_KERNELS["empty_strided"] = _empty_strided


def _get_aten_lib():
    """懒建 ``Library("aten", "IMPL", dispatch_key="PrivateUse1")``。"""
    global _LIB
    if _LIB is None:
        import torch

        _LIB = torch.library.Library("aten", "IMPL", dispatch_key="PrivateUse1")
    return _LIB


def backend_module() -> ModuleType:
    """返回已构造的 ``torch.npu`` 后端模块（供自测）。"""
    return _BACKEND_MOD  # type: ignore[return-value]


def install() -> None:
    """装 PrivateUse1 后端挂钩（幂等）。

    前置：``torch.utils.rename_privateuse1_backend("npu")`` **已调用**——
    否则 torch 不认 ``npu`` 这个 device 名，以下注册无意义。

    步骤：
    1. 在 ``PrivateUse1`` 上注册 ``aten::empty.memory_format``（张量可造）
    2. 确保 ``sys.modules["torch.npu"]`` 存在（torch 造 npu 张量时会 import 它）
    """
    global _REGISTERED, _BACKEND_MOD
    if _REGISTERED:
        return
    try:
        import torch
    except ImportError:
        return

    # 0) 顺序自检（★2026-09-18 验证代理指出本函数原为"非原子操作"：单独调用而不先
    #    rename → 造张量报 `RuntimeError: Expected one of cpu, cuda, ...`）。
    #    真流程 `patch_torch` 满足此前提，但自检可消除顺序耦合。
    #    `rename_privateuse1_backend` 幂等（重复调用不报错，亲验），故直接调更稳
    #    （无需依赖 `_get_privateuse1_backend_name`，该 API 在老 torch 上不存在）。
    try:
        torch.utils.rename_privateuse1_backend("npu")
    except (AttributeError, RuntimeError):
        pass  # 老 torch 无此 API / 其他后端已改名：忽略

    # 1) aten kernel（PrivateUse1）
    lib = _get_aten_lib()
    for name, fn in _ATEN_KERNELS.items():
        try:
            lib.impl(name, fn, "PrivateUse1")
        except Exception:
            pass  # 已注册（重复 install）或 torch 不支持该 op

    # 2) 补 A2 缺口：`.npu()` 方法（19 处）+ 字面量 device="npu"（2 处）——
    #    详见 _patch_tensor_npu_method / _patch_tensor_factory 的 docstring。
    _patch_tensor_npu_method()
    _patch_tensor_factory()
    _patch_tensor_to()
    _patch_zero_inplace_trace()   # #568 诊断：只记日志，不改语义
    # ★#568：`_patch_big_alloc_trace()` 已**停用**（勿再挂）——
    #   包装 `Tensor.new_empty` 会把 HCCL/Gloo 分布式初始化卡死（实测 >13 min
    #   无进展，正常 90 s）。详见该函数 docstring。
    _start_malloc_trim_thread()   # #568 削减：env 开启时周期性 malloc_trim(0)
    # #568 收尾：给本进程大块打 MADV_MERGEABLE ⟹ 宿主 KSM 可合并全零页。
    #   进程级标记，不影响别人；env MOCK_KSM_HINT 控制（默认开，=0 关）。
    try:
        from mock_torch_npu import ksm_hint as _ksm
        _ksm.install()
    except Exception:  # noqa: BLE001 - 可选模块缺位不阻断装配
        pass
    try:                          # #568 诊断：SIGUSR1 dump 大对象持有者
        from mock_torch_npu import anon_dump as _anon_dump
        _anon_dump.install()
    except Exception:  # noqa: BLE001 - 诊断模块缺位不阻断装配
        pass

    # 3) 确保 torch.npu 后端模块可 import（torch 造 device="npu" 张量时 import 它）
    mod = sys.modules.get("torch.npu")
    if mod is None:
        mod = getattr(torch, "npu", None)
    if mod is not None:
        sys.modules.setdefault("torch.npu", mod)
    _BACKEND_MOD = mod

    _REGISTERED = True


def register_dual_key(lib, name: str, impl: Callable,
                      primary_key: str = "PrivateUse1") -> None:
    """把一个 op 同时注册到 ``primary_key``（贴真）与 ``CPU``（mock 内可调）。

    Args:
        lib: ``torch.library.Library`` 实例（op 的 DEF 库）。
        name: op 名。
        impl: 实现函数（两处**同一对象**，无 mock 分支）。
        primary_key: 主 dispatch key（默认 ``PrivateUse1``，贴真环境）。

    Note:
        mock 内张量的真实 backend 是 CPU（见模块头注的硬边界），故 **CPU 注册是
        mock 可调的必要条件**；PrimaryUse1 注册保留，使真环境行为逐字一致。
        两者都是"注册同一实现"，不构成 ``if is_mock`` 双分支。
    """
    for key in (primary_key, "CPU"):
        try:
            lib.impl(name, impl, dispatch_key=key)
        except Exception:
            pass  # 该 key 已注册 / 不适用


def is_installed() -> bool:
    return _REGISTERED


# ============================================================
# A2 缺口补丁（2026-09-18 只读扫描 + 亲验实测后新增）
# ============================================================

# ★为什么需要这一层（一手证据，2026-09-18）：
#   路线 A2 只解决"`torch.empty(device="npu")` 可造"，但真源码里还有两种形态
#   **绕过 `aten::empty.memory_format`**，会在 C++ 层撞
#   `isPrivateUse1HooksRegistered() == False`：
#
#   | 形态 | 真源码处数 | 代表锚点 |
#   |---|---|---|
#   | `.npu()` 方法 | **19**（非测试） | `attention/mla_v1.py:535`（MLA 主路径）、
#   |             |            | `ops/linear_op.py:314`、`attention/fa3_v1.py:122,134`、`quantization/methods/w4a8.py`(5) |
#   | 字面量 `device="npu"` | **2** | `attention/attention_v1.py:422`、`ops/fused_moe/fused_moe.py:435` |
#
#   ★**反而不踩边界的**（重要，勿误判为缺口）：真源码里 **35+ 处**
#   `torch.tensor(..., device=<变量>)`（`k_cache.device` / `self.device` 等），
#   在 mock 下变量解析结果就是 **cpu**（因 mock 张量是 cpu 张量）→ `torch.tensor`
#   收到 `device=cpu` **正常通过**。典型如 P/D KV 传输核心
#   `distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py:874,899,905`
#   （紧邻 `transpose_kv_cache_by_block` 调用点）——亲验实测通过。
#   ⟹ **无需升级到 A1（自编译 C++ 扩展）**，纯 Python 补下面两层即可。

_TENSOR_PATCHED = False
_TENSOR_FN_PATCHED = False
_TO_PATCHED = False


def _npu_method(self, *args, **kwargs):
    """``Tensor.npu()`` 的 mock 实现：mock 下 npu 即 host 内存 → 等价于 ``.to("cpu")``。

    真实现把张量搬到 NPU（HBM）；mock 保"调用成功 + 张量可用"这一可观察行为
    （对齐 C10 决议：显存是纯逻辑记账值，不映射物理内存）。
    """
    return self.to("cpu")


def _pin_memory_method(self, device=None, *, non_blocking: bool = False):
    """``Tensor.pin_memory()`` 的 mock 实现：**直通返回自己**（★F39）。

    ★为什么必须拦（容器内实测 2026-09-21 ``/tmp/f47_tp2.log``）::

        vllm_ascend/worker/block_table.py:280
        self.block_table.cpu[:num_reqs].clone().pin_memory(),
        RuntimeError: Please register PrivateUse1HooksInterface by
        `RegisterPrivateUse1HooksInterface` first.

    无真 NPU 时 pinned memory 的加速器判定走 C++ 内部（``at::getAccelerator``），
    Python 层不可见 ⟹ 只能在**方法本身**（伸向硬件的调用点，方案 B）落地。
    ★``_drop_pin_memory``（:263）只管**工厂参数**形态
    （``torch.tensor(..., pin_memory=True)``），**管不到方法形态** ⟹ 必须另补本函数。

    ★语义影响（为何安全）：``pin_memory`` 是**纯 host 侧性能优化**
    （锁页内存加速 H2D 拷贝），**不改变功能语义** —— 张量数据/dtype/shape/
    设备落点全不变；真源码用它只是加速（``block_table.py:280`` 把 block table
    搬成 pinned 以便快速传给 NPU）。mock 不模拟性能（主人不关心），
    故直通无害。与 ``_drop_pin_memory`` 的判据完全一致。
    """
    return self


def _is_pinned_method(self, device=None) -> bool:
    """``Tensor.is_pinned()`` 的 mock 实现：**返 True**（★F39 配套）。

    ★为什么返 True（而非 False）：与本模块 :func:`_pin_memory_method` 的
    直通语义**必须一致** —— 真机上这些张量确实 pinned，mock 下
    ``pin_memory()`` 直通（不真 pin）⟹ 逻辑上"已 pinned"。
    若返 False，则 ``pin_memory()`` 直通与 ``is_pinned()=False`` 自相矛盾，
    且触发 ``prefetch.py:259`` 的断言（ascend platform 的
    ``is_pin_memory_available()`` 硬返 True ⟹ ``should_pin_memory()=True``）。

    ★为什么必须覆盖（而非用原方法）：无真 NPU 时原 C++ 方法本身抛
    ``RuntimeError: Please register PrivateUse1HooksInterface ...``
    （容器内亲验：`torch.zeros(4,4).is_pinned()` 直接抛）。
    """
    return True


def _patch_tensor_npu_method() -> None:
    """给 ``torch.Tensor`` 挂 ``npu()`` / 覆写 ``pin_memory()``（幂等）。

    ★真源码 19 处用 `.npu()`（含 MLA 主路径 `mla_v1.py:535`）——
    不补则 `AttributeError: 'Tensor' object has no attribute 'npu'`。
    ★★F39：`.pin_memory()` 方法形态必须覆写（见 :func:`_pin_memory_method`）——
    `block_table.py:280` 在**推理首步**就调它 ⟹ 不补则 engine core 当场死。
    """
    global _TENSOR_PATCHED
    if _TENSOR_PATCHED:
        return
    import torch

    if not hasattr(torch.Tensor, "npu"):
        torch.Tensor.npu = _npu_method  # type: ignore[attr-defined]
    if not hasattr(torch.Tensor, "is_npu"):
        torch.Tensor.is_npu = property(  # type: ignore[attr-defined]
            lambda self: self.device.type in ("npu", "privateuseone")
        )
    if not getattr(torch.Tensor.pin_memory, "_mock_f39_wrapped", False):
        _pin_memory_method._mock_f39_wrapped = True  # type: ignore[attr-defined]
        torch.Tensor.pin_memory = _pin_memory_method  # type: ignore[assignment]
    # ★F39 配套：``is_pinned()`` 必须**与 pin_memory() 的直通语义一致**。
    #   真机这些张量确实是 pinned；mock 下 pin_memory() 直通（不真 pin）⟹
    #   "逻辑上已 pinned" ⟹ 返 True 才自洽。
    #   ★不返 True 的后果（真源码实测）：`prefetch.py:259`
    #   ``assert not should_pin_memory() or cpu_storage.is_pinned()`` ——
    #   ascend platform 的 `is_pin_memory_available()` **硬返回 True**
    #   （`vllm_ascend/platform.py:885`）⟹ should_pin_memory()=True ⟹
    #   断言必失败。且 `is_pinned()` 本身在无真 NPU 时也抛同一个
    #   PrivateUse1HooksInterface 错（容器内亲验）⟹ 不覆盖则连"读"都过不去。
    if not getattr(torch.Tensor.is_pinned, "_mock_f39_wrapped", False):
        _is_pinned_method._mock_f39_wrapped = True  # type: ignore[attr-defined]
        torch.Tensor.is_pinned = _is_pinned_method  # type: ignore[assignment]
    _TENSOR_PATCHED = True


def _resolve_npu_device(dev):
    """把解析结果确为 npu 的 device 改写成 cpu；其它原样返回（共享给 to/tensor 包装）。"""
    if dev is None:
        return None
    import torch

    try:
        if isinstance(dev, str):
            if dev == "npu" or dev.startswith("npu:"):
                return "cpu"
        elif isinstance(dev, torch.device):
            if dev.type == "npu":
                return torch.device("cpu")
    except Exception:
        pass
    return dev


def _is_npu_device(dev) -> bool:
    """解析结果是否确为 npu（供工厂包装判定「原本是 NPU 语义」）。"""
    if dev is None:
        return False
    import torch

    try:
        if isinstance(dev, str):
            return dev == "npu" or dev.startswith("npu:")
        if isinstance(dev, torch.device):
            return dev.type == "npu"
    except Exception:
        pass
    return False


def _drop_pin_memory(kwargs: dict) -> None:
    """去掉 ``pin_memory=True``（F11）。

    ★为什么必须拦：``torch.tensor(..., pin_memory=True)`` 在 C++ 侧走
    ``at::getAccelerator()`` 判定"由哪个加速器提供 pinned memory"，
    无真 NPU 时抛
    ``RuntimeError: Please register PrivateUse1HooksInterface by
    `RegisterPrivateUse1HooksInterface` first.``
    （容器内实测：同一调用 ``pin_memory=False`` 成功、``True`` 必失败）。

    ★为什么 Python 遮蔽不够：``torch._C._get_accelerator()`` **已**被
    F9 补丁改成返回 ``cpu``（实测生效），但这条路径**不走它** ——
    pinned memory 的加速器判定是 C++ 内部直调，Python 层不可见
    ⟹ 唯一的 Python 侧落点就是**工厂参数本身**（方案 B：替换伸向硬件的调用点）。

    ★语义影响（为何安全）：``pin_memory`` 是**纯 host 侧性能优化**
    （锁页内存加速 H2D 拷贝），**不改变功能语义** —— 张量数据、dtype、
    shape、设备落点全不变。真源码用它只是加速（`PIN_MEMORY` 的来源
    `vllm/utils/torch_utils.py:73` 也仅按 WSL 平台判定）。
    mock 不模拟性能（主人不关心），故去掉无害。
    """
    if kwargs.get("pin_memory"):
        kwargs["pin_memory"] = False


def _patch_tensor_to() -> None:
    """包装 ``Tensor.to``：把 ``device="npu"`` / ``torch.device("npu")`` 改写成 cpu。

    ★为什么必须补（2026-09-18 **第二轮**验证代理对抗发现 + 主代理亲验复现）：
    ``x.to("npu")`` / ``x.to(device="npu")`` / ``x.to(torch.device("npu"))``
    **三种形态全 FAIL**（``RuntimeError: PyTorch is not linked with support for npu devices``）
    —— 走 C++ device 转换路径，与 ``torch.tensor`` 同源。真源码 2 处字面量：

    - ``patch/worker/patch_v2/patch_uva.py:156``（``self._cpu[dirty_rows].to(device="npu")``）
    - ``xlite/xlite.py:384``（``freq_cis.to(device="npu")``）

    **可达性（亲验）**：``xlite`` 受 ``XliteGraphConfig.enabled``（默认 **False**，
    ``ascend_config.py:686``）门控；``UvaBufferWrapper``（``patch_uva.py:123``）无本仓
    实例化点（由上游 GPU worker 路径触发）⟹ **DSV4 MVP 基线路径不可达**。
    但补上成本极低（纯 Python，与 ``.npu()`` 同模式），且消除后续走 UVA/xlite 时的隐雷。

    ★安全性（亲验）：**只改写解析结果确为 npu 的 device**；``dtype`` 转换
    （``.to(torch.float64)``）、``.to("cpu")``、``non_blocking`` 参数均不受影响。
    """
    global _TO_PATCHED
    if _TO_PATCHED:
        return
    import torch

    if getattr(torch.Tensor.to, "_mock_npu_wrapped", False):
        _TO_PATCHED = True
        return

    _orig_to = torch.Tensor.to

    def _patched_to(self, *args, **kwargs):
        if args:
            args = (_resolve_npu_device(args[0]),) + args[1:]
        if "device" in kwargs:
            kwargs["device"] = _resolve_npu_device(kwargs["device"])
        return _orig_to(self, *args, **kwargs)

    _patched_to._mock_npu_wrapped = True  # type: ignore[attr-defined]
    _patched_to._mock_orig = _orig_to     # type: ignore[attr-defined]
    torch.Tensor.to = _patched_to         # type: ignore[assignment]
    _TO_PATCHED = True


# 需包装的张量工厂族（★同一改写逻辑适用于全部）：
# `torch.tensor`（device 字面量） + `zeros/ones/empty/full/arange`（pin_memory）。
#
# ★B13（2026-10-10 v0.30 适配）：追加 `*_like` 族。v0.30 的
# `model_executor/model_loader/utils.py:196`（`device_loading_context` 退出时
# 恢复 CPU 常驻权重）写：
#     p.data = torch.empty_like(p.data, device="cpu", pin_memory=use_pin_memory)
#     RuntimeError: Please register PrivateUse1HooksInterface ...
# —— `pin_memory=True` 触发 C++ `at::getAccelerator()` 私有后端判定（与
# `torch.tensor(..., pin_memory=True)` 同源，见 `_drop_pin_memory` docstring）；
# 而 `empty_like` 不在原族里 ⟹ 补包装后即可去 pin_memory + 改写 device。
# ★`*_like` 首参是"参照张量"（可能为 mock 的 cpu 张量）；包装只动
# `device=`/`pin_memory=` 两个 **kwargs**，不动参照张量语义 ⟹ 安全。
_FACTORY_FNS = (
    "tensor", "zeros", "ones", "empty", "full", "arange",
    "empty_like", "zeros_like", "ones_like", "full_like",
)


def _ksm_on() -> bool:
    """``MOCK_KSM_HINT`` 是否开启（#568 收尾）。

    ★做成模块级布尔缓存而非每次读 env：热路径（每次工厂调用）只多一次属性读，
    避免 ``os.environ.get`` 的字符串比较开销。
    """
    return _KSM_ON


def _init_ksm_flag() -> None:
    """默认 **开**（主人 2026-11-03「有效就默认开启」；实测 4 GiB 全零 100% 回收）。"""
    global _KSM_ON
    _KSM_ON = os.environ.get("MOCK_KSM_HINT", "1") not in ("", "0", "false", "False")


_KSM_ON = False
_init_ksm_flag()


def _kv_lazy_enabled() -> bool:
    raw = os.environ.get("MOCK_KV_LAZY", "1")
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return True


def _kv_lazy_cpu_enabled() -> bool:
    """CPU 侧大 zeros（offload CPU 池 `torch.zeros((N,M),device=cpu)` 等）也惰性。

    依据主人 2026-10-26 原则（memory `feedback/mock_910b_memory_compress_ignore_unchecked`）：
    mock 下这类池**数据为空**（载入才写）+ **不校验 CPU/内存真执行** ⟹ 可忽略其一致性、
    直接压缩（torch.empty 物理按写分配；shape/dtype/device 不变）。默认 1 开。
    """
    raw = os.environ.get("MOCK_KV_LAZY_CPU", "1")
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return True


def _factory_device_is_cpu(kwargs) -> bool:
    """工厂 kwargs 里 device 解析后是不是 CPU（未传 = 默认 CPU）。"""
    dev = kwargs.get("device", "cpu")
    if dev is None:
        return True
    top = getattr(dev, "type", None)
    if isinstance(top, str):
        return top == "cpu"
    if isinstance(dev, str):
        return dev.split(":", 1)[0] == "cpu"
    return False


def _kv_lazy_min_bytes() -> int:
    raw = os.environ.get("MOCK_KV_LAZY_MIN_BYTES", "134217728")  # 128 MiB
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 134217728


# ★#514 主人方案「统一缓冲区」（2026-10-27 默认开）：KV 数据面（无人消费内容）的所有
#   大 zero 分配共享**一个**进程级 int8 storage（虚拟映射收敛为一块、物理按 lazy 写分配），
#   每个 KV 张量 = 该 storage 的一个带偏移视图（data_ptr 各自不同、shape/dtype/stride 全真）。
#   默认 `MOCK_KV_SHARED_BYTES`=100GiB（覆盖 DSV4 32GiB / GLM KV + 余量，防回绕）；显式
#   `=0` 关闭（回退逐块 lazy 基线）；>0 自定义容量（虚拟一块、物理按写）。
_KV_SHARED_DEFAULT_BYTES: int = 107374182400  # 100 GiB
_KV_SHARED_BLOCK: object = None       # torch.uint8 storage 容器（flat 1-D）
_KV_SHARED_BLOCK_NUMEL_BYTES: int = 0
_KV_SHARED_OFF: int = 0


def _kv_shared_enabled() -> int:
    """共享块容量字节数（>0 生效；默认 100GiB，`MOCK_KV_SHARED_BYTES=0` 显式关）。"""
    raw = os.environ.get("MOCK_KV_SHARED_BYTES", str(_KV_SHARED_DEFAULT_BYTES))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _KV_SHARED_DEFAULT_BYTES


def _kv_shared_alloc(fname: str, args, kwargs):
    """统一缓冲区：从进程级共享 storage 切一段，按用户真实 shape/dtype 返回视图。

    返回张量 share 同一块进程级 storage（data_ptr 因偏移各异不同，`untyped_storage()`
    都指向同一基址），shape/dtype/stride 全真 ⟹ CV7/L2/register/`_fmt_tensors` 读的
    结构属性不受影响；物理按写分配（mock 前向不写 KV ⟹ 一块共享、物理≈0）——
    正是主人 #514「传输用统一一个缓冲区代替，而不是给每个 kv cache 分配一块」。
    """
    global _KV_SHARED_BLOCK, _KV_SHARED_BLOCK_NUMEL_BYTES, _KV_SHARED_OFF
    import torch as _t

    if "_like" in fname:
        ref = args[0] if args else kwargs.get("input")
        if ref is None:
            return None
        shape = tuple(ref.shape)
        dt = kwargs.get("dtype", None) or ref.dtype   # zeros_like 缺省 dtype = ref.dtype
    else:
        # ★varargs 形态（#567）：与 `_kv_lazy_is_large` 同一归一，否则
        #   `torch.zeros(256, 262144)` 只取第一维 ⟹ 共享块切错尺寸。
        shape = _shape_from_factory_args(args, kwargs)
        if shape is None:
            return None
        dt = kwargs.get("dtype", None) or _t.float32  # zeros 缺省 dtype = float32
    if not shape or any(s <= 0 for s in shape):
        return None

    # dtype 可能是字符串字面量（真源码偶用 `dtype="int8"`）⟹ view()/itemsize 需 torch.dtype
    if not isinstance(dt, _t.dtype):
        dt = getattr(_t, dt, None) if isinstance(dt, str) else None
    if dt is None:
        return None

    numel = 1
    for s in shape:
        numel *= s

    itemsize = dt.itemsize
    need = numel * itemsize   # 字节

    cap = _kv_shared_enabled()
    if cap <= 0:
        return None
    if need > cap:
        return None   # 单块超容量：兜底逐块 lazy（保功能），共享块只收得下的块
    if _KV_SHARED_BLOCK is None:
        _KV_SHARED_BLOCK = _t.empty(cap, dtype=_t.uint8)  # 一次映射一整块（物理按写）
        _KV_SHARED_BLOCK_NUMEL_BYTES = _KV_SHARED_BLOCK.numel()
        _KV_SHARED_OFF = 0
        # #568 收尾：KV 数据面共享块是进程内最大一块（默认 100 GiB 虚拟），
        #   一次打好 MERGEABLE ⟹ 各 worker 同内容页可被 KSM 合并。
        if _KSM_ON:
            try:
                from mock_torch_npu import ksm_hint as _ksm
                _ksm.hint(_KV_SHARED_BLOCK)
            except Exception:  # noqa: BLE001
                pass

    if _KV_SHARED_OFF + need > _KV_SHARED_BLOCK_NUMEL_BYTES:
        _KV_SHARED_OFF = 0   # 循环复用（mock 前向不真写 KV，内容不计；数据面物理≈0）

    off_bytes = _KV_SHARED_OFF
    _KV_SHARED_OFF = off_bytes + need

    # 按「字节数 need」切 int8 段 → 目标 dtype → reshape 回原 shape（结构字段真全、share 同一块）
    byte_view = _t.as_strided(_KV_SHARED_BLOCK, size=(need,), stride=(1,),
                              storage_offset=off_bytes)
    typed = byte_view.view(dt) if dt is not None else byte_view
    return typed.reshape(shape)


def _dtype_itemsize(dt) -> int:
    if dt is None:
        return 4
    if isinstance(dt, str):
        return {"int8": 1, "uint8": 1, "int16": 2, "int32": 4, "int64": 8,
                "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}.get(dt, 4)
    return getattr(dt, "itemsize", 4)


def _shape_from_factory_args(args, kwargs):
    """把工厂调用的 shape 参数归一到维度元组（支持 varargs / tuple / int）。

    torch 三种合法形态都要认：
      - ``torch.zeros(256, 262144)``        ⟹ args=(256, 262144)  ⟹ (256, 262144)
      - ``torch.zeros((256, 262144))``      ⟹ args=((256, 262144),) ⟹ (256, 262144)
      - ``torch.zeros(67_108_864)``         ⟹ args=(67108864,)     ⟹ (67108864,)
      - ``torch.zeros(size=(256, 262144))`` ⟹ 走 kwargs

    ★为什么必须归一（2026-11-02 实锤，见 `_kv_lazy_is_large` 注释）：只取 ``args[0]``
    会把 varargs 形态的第一维当成完整 shape，算出极小 numel ⟹ 大张量漏判为小张量。

    Returns:
        tuple[int, ...] 或 None（无法推导 ⟹ 调用方按"非大张量"处理，保真优先）。
    """
    if args:
        # 单个序列参数（tuple/list/torch.Size）⟹ 直接用
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            try:
                return tuple(int(s) for s in args[0])
            except (TypeError, ValueError):
                return None
        # varargs（多个 int）⟹ 合并
        out = []
        for a in args:
            if isinstance(a, int):
                out.append(a)
            elif isinstance(a, (tuple, list)):
                try:
                    out.extend(int(s) for s in a)
                except (TypeError, ValueError):
                    return None
            else:
                return None   # 含非整型（如 _like 的 ref tensor）⟹ 不推导
        return tuple(out) if out else None
    raw = kwargs.get("size")
    if raw is None:
        return None
    if isinstance(raw, int):
        return (raw,)
    try:
        return tuple(int(s) for s in raw)
    except (TypeError, ValueError):
        return None


def _log_shape(args, kwargs):
    """诊断日志用的 shape 显示（list 或 None）。

    与 `_shape_from_factory_args` 的分工：那个给**判据**用（只认 int shape）；
    这个给**日志**用，还要能显示 `zeros_like(ref)` 的 ref.shape（Tensor 形态）。
    ★#567：varargs 多位置参数也要合并显示，否则日志里 `torch.zeros(256,262144)`
    会显示成 `[256]`，与真实分配量对不上（曾据此误判"未 lazy"）。
    """
    if args and not hasattr(args[0], "shape"):
        s = _shape_from_factory_args(args, kwargs)
        return list(s) if s is not None else None
    shape = args[0] if args else kwargs.get("size")
    if shape is None:
        return None
    if isinstance(shape, int):
        return [shape]
    if hasattr(shape, "shape") and not isinstance(shape, (tuple, list)):
        # zeros_like(ref) 的 ref 是 Tensor：list(Tensor) 会迭代 1.9 亿元素秒级卡死
        return list(tuple(shape.shape))
    try:
        return list(shape)
    except TypeError:
        return None


def _kv_lazy_is_large(name, args, kwargs) -> bool:
    """判定型式：zeros(shape[, dtype]) 或 zeros_like(ref[, dtype]) 且 numel×dtype≥阈值。"""
    try:
        if "_like" in name:
            ref = args[0] if args else kwargs.get("input")
            if ref is None:
                return False
            size = tuple(ref.shape)
        else:
            # ★varargs 形态（2026-11-02 修，#567）：`torch.zeros(256, 262144)` 是
            #   **多个位置参数**，`args[0]` 只是第一维（256）⟹ 原判据算出
            #   256×4B=1KB < 128MiB ⟹ 误判"非大张量"⟹ 不 lazy ⟹ 真清零占物理。
            #   实证：vllm `patch_uva.py:132 UvaBufferWrapper` 的
            #   `torch.zeros(size, dtype=..., device="cpu", pin_memory=True)` 正是此形态，
            #   导致 `[max_num_seqs, max_model_len]` 索引表（P 侧 256×262144×4B=256MiB，
            #   每 worker 多份）在 mock 下**未被懒化**，单 worker 多吃 8~10GB 物理。
            #   修法：位置参数全为 int/元组时**合并为完整 shape**（与 torch 语义一致）。
            #   ★不改分配语义、不绑定 vllm 类名（守「禁硬编码名字清单」硬约束）。
            size = _shape_from_factory_args(args, kwargs)
            if size is None:
                return False
            size = tuple(size)
        n = 1
        for s in size:
            n *= int(s)
        e = _dtype_itemsize(kwargs.get("dtype"))
        return n * e >= _kv_lazy_min_bytes()
    except Exception:  # noqa: BLE001 - 推导失败不惰性（保真优先）
        return False


def _kv_lazy_log(name, args, kwargs, nbytes: int) -> None:
    """诊断落盘（env `MOCK_KV_LAZY_LOG` 指向文件时开）：记 lazy 命中的分配形态。

    用途：#509 验证 worker 内 KV 大分配是否真的被懒化（判断 RSS 是否应降）。
    默认关闭；命中即写一行（线程安全靠单行原子追加）。
    """
    import os as _os
    p = _os.environ.get("MOCK_KV_LAZY_LOG", "")
    if not p:
        return
    try:
        shape = _log_shape(args, kwargs)
        with open(p, "a", encoding="utf-8") as f:
            f.write("%s|pid=%d|nbytes=%d|shape=%s|dtype=%s\n" % (
                name, _os.getpid(), nbytes, shape, kwargs.get("dtype")))
    except Exception:  # noqa: BLE001 - 诊断日志失败忽略
        pass


_OBS_STACK_DONE = {}      # pid -> set(序号)，每 pid 最多采 N 条栈，防日志爆炸
_OBS_STACK_SEEN = set()   # (pid, factory_name) 去重，同形态只采一次


def _patch_zero_inplace_trace() -> None:
    """★#568 诊断：追踪 `Tensor.zero_()` / `Tensor.fill_(0)` 对大张量的调用。

    背景：worker 匿名大块里 92.7% 是**纯全零物理页**（61 GiB@20 worker），
    但 `torch.zeros` 已全部 lazy 成 `torch.empty`（日志证实 lazy=True 占满）。
    ⟹ 零是**惰性分配之后**被某个 in-place 清零操作写出来的，绕过了工厂层判据。
    本函数只在 `MOCK_KV_LAZY_LOG` 开启时记录（每 pid 每方法最多 8 条栈），
    默认零开销、零语义影响。
    """
    import torch

    if getattr(torch.Tensor.zero_, "_mock_568_wrapped", False):
        return

    _orig_zero = torch.Tensor.zero_
    _seen = set()

    def _zero_patched(self, *a, **kw):
        p = os.environ.get("MOCK_KV_LAZY_LOG", "")
        if p:
            try:
                nb = self.numel() * self.element_size()
                if nb >= (1 << 30) and (os.getpid(), "zero_") not in _seen:
                    _seen.add((os.getpid(), "zero_"))
                    import traceback as _tb
                    frames = ["%s:%d %s" % (
                        fr.filename.split("/site-packages/")[-1].split("/")[-1],
                        fr.lineno, fr.name) for fr in _tb.extract_stack()[-18:-1]]
                    with open(p + ".stack", "a", encoding="utf-8") as f:
                        f.write("ZERO_|pid=%d|%.0fMB|shape=%s| %s\n" % (
                            os.getpid(), nb / 1048576, list(self.shape),
                            " <- ".join(frames)))
            except Exception:  # noqa: BLE001
                pass
        return _orig_zero(self, *a, **kw)

    _zero_patched._mock_568_wrapped = True  # type: ignore[attr-defined]
    torch.Tensor.zero_ = _zero_patched  # type: ignore[assignment]


def _start_malloc_trim_thread() -> None:
    """★#568 削减：周期性 ``malloc_trim(0)`` 把 glibc arena 的空闲堆还给 OS。

    实测背景（2026-11-02，C48-SMG 1:1 P2/D2，20 worker）：
    单个 worker 的匿名 rw-p 段 Rss 8.08 GiB，抽样读页 **98.3% 内容全零**，
    smaps 显示 `Anonymous == Private_Dirty == Referenced` ⟹ 页被写过。

    ★★两次否证实验（2026-11-02 `/tmp/trim_test.py` / `trim_test2.py`）：
    - 8×2 GiB ``malloc``+``memset``+``free`` ⟹ Rss 16399 → 14 MB（mmap 块 munmap）；
    - 512×4 MB（稳走 arena）+``free`` ⟹ Rss 2093 → 14 MB（heap_trim + munmap）。
    ⟹ **glibc 不会把已 free 的堆留着不放** ⟹ 那 8 GiB **不是空闲堆，
    而是仍被引用的活内存**（`gc.get_objects()` 里可查到 768 MB / 907 MB 的
    workspace 张量，`as_strided` 视图共享同一 storage）。

    ⟹ **`malloc_trim` 对这批内存预期无效**（它们不是 free 出来的空洞）。
    本开关保留作**通用卫生手段**（长时间跑流时回收零散空洞），但**默认关闭**；
    真正的削减落点是"让 mock 不往里写零"（见 `_patch_big_alloc_trace`）。

    ★语义影响：**零**。`malloc_trim` 只把**已空闲**的堆页 `madvise(DONTNEED)`
    还给 OS，不移动、不释放任何仍被引用的对象。

    ★开关：``MOCK_MALLOC_TRIM_SEC``（默认 **0 = 关闭**，零开销）。设为 >0 时
    每 N 秒调一次；``MOCK_MALLOC_TRIM_LOG`` 指文件时每次记一行 Rss 前后对比。
    """
    raw = os.environ.get("MOCK_MALLOC_TRIM_SEC", "0")
    try:
        period = float(raw)
    except (TypeError, ValueError):
        period = 0.0
    if period <= 0:
        return
    if getattr(_start_malloc_trim_thread, "_started", False):
        return
    _start_malloc_trim_thread._started = True  # type: ignore[attr-defined]

    import ctypes
    import threading
    import time

    try:
        _libc = ctypes.CDLL("libc.so.6", use_errno=True)
        _trim = _libc.malloc_trim
        _trim.argtypes = [ctypes.c_int]
        _trim.restype = ctypes.c_int
    except Exception:  # noqa: BLE001 - 无 libc（非 glibc 平台）则静默跳过
        return

    _logp = os.environ.get("MOCK_MALLOC_TRIM_LOG", "")

    def _rss_kb() -> int:
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        return int(ln.split()[1])
        except Exception:  # noqa: BLE001
            pass
        return -1

    def _loop() -> None:
        while True:
            time.sleep(period)
            try:
                before = _rss_kb()
                _trim(0)
                after = _rss_kb()
                if _logp and before >= 0:
                    with open(_logp, "a", encoding="utf-8") as f:
                        f.write("TRIM|pid=%d|before=%dKB|after=%dKB|freed=%dMB\n"
                                % (os.getpid(), before, after, (before - after) // 1024))
            except Exception:  # noqa: BLE001 - 后台线程永不致死主流程
                pass

    threading.Thread(target=_loop, daemon=True, name="mock-malloc-trim").start()


def _patch_big_alloc_trace() -> None:
    """★#568 诊断：追踪所有**绕过工厂**的大分配创建点（`empty_like`/`new_empty`/…）。

    为什么需要：SIGUSR1 dump（`anon_dump.py`）在 worker 里查到 55 个
    `torch.int32 [64, 6144, 512]`（768 MB）和 `[77440, 6144]` bf16（907 MB）
    的 workspace 张量，它们**全部 share 同一 storage**（ptr 差 4-8 KB），
    物理上只占少数几块，但合计仍是单 worker 8 GiB 匿名 rss 的主体
    （实测 98.3% 页内容全零）。

    ★`_FACTORY_FNS` 只包 `torch.*` 函数形态；`MOCK_KV_LAZY_LOG` 里
    **查不到** 805306368 字节（768 MB）的记录 ⟹ 这些分配走的是
    **`Tensor` 方法形态**（`x.new_empty(...)` / `torch.empty_like(x)` 的方法版）
    或 aten 直调，工厂钩子抓不到。

    本函数包 `Tensor.new_empty` / `new_zeros` / `new_full` / `new_empty_strided`
    （纯 Python 方法，零语义影响），在 `MOCK_KV_LAZY_LOG` 开启且分配 ≥1 GiB 时
    记一行**调用栈**，每 pid 每方法最多 8 条。默认零开销。

    ★为什么只记不拦：这些张量在 1:1 真实参数下**形状必须为真**（6144 =
    `max_num_batched_tokens`，是 MoE/attention 的真实 workspace 几何）；
    mock 不缩功能。记清来源后再决定能否“不写零 / 不 touch”。

    ★★**默认不装，且实测有害 —— 勿再启用**（2026-11-03）：
    即使只在 `MOCK_ALLOC_TRACE=1` 下装配，两次带此包装的启动都**卡死在
    `parallel_state.py:1568 world_size=16 ... backend=hccl` 之后的 Gloo
    初始化**（正常 90 秒，实际 >13 分钟无进展）。
    原因：`new_empty` 在 HCCL/Gloo 建链路径上被高频调用，包一层 Python
    函数（每次 `os.environ.get` + 计数 + `traceback.extract_stack`）在
    spawn 子进程里引入锁/GIL 争用，直接拖死分布式初始化。

    ⟹ **静态源码分析 + `anon_dump.py`（SIGUSR1，零热路径开销）才是正确
    手段**。本函数保留仅为记录这段踩坑，实际不可用。
    """
    import torch

    if getattr(torch.Tensor, "_mock_568_alloc_trace", False):
        return
    if os.environ.get("MOCK_ALLOC_TRACE", "") not in ("1", "true", "True"):
        return

    _seen = set()
    _counts = {}

    def _wrap(method_name):
        orig = getattr(torch.Tensor, method_name, None)
        if orig is None:
            return None

        def _patched(self, *a, **kw):
            r = orig(self, *a, **kw)
            p = os.environ.get("MOCK_KV_LAZY_LOG", "")
            if p:
                try:
                    nb = r.numel() * r.element_size()
                    pid = os.getpid()
                    key = (pid, method_name)
                    if nb >= (1 << 30) and _counts.get(key, 0) < 8:
                        _counts[key] = _counts.get(key, 0) + 1
                        import traceback as _tb
                        frames = ["%s:%d %s" % (
                            fr.filename.split("/site-packages/")[-1].split("/")[-1],
                            fr.lineno, fr.name)
                            for fr in _tb.extract_stack()[-22:-1]]
                        with open(p + ".stack", "a", encoding="utf-8") as f:
                            f.write("NEWALLOC|pid=%d|%s|%.0fMB|shape=%s| %s\n" % (
                                pid, method_name, nb / 1048576.0,
                                list(r.shape), " <- ".join(frames)))
                except Exception:  # noqa: BLE001
                    pass
            return r

        _patched._mock_568_alloc_trace = True  # type: ignore[attr-defined]
        return _patched

    for name in ("new_empty", "new_zeros", "new_full", "new_empty_strided"):
        w = _wrap(name)
        if w is not None:
            setattr(torch.Tensor, name, w)
    torch.Tensor._mock_568_alloc_trace = True  # type: ignore[attr-defined]


def _observe_big_zeros(name, args, kwargs, was_npu: bool, lazy: bool) -> None:
    """观察日志（env `MOCK_KV_LAZY_LOG` 指向文件时开）：**所有**大 Factory 分配
    都记一行（含 was_npu / device 实值 / 是否 lazy）——无论 lazy 是否命中。

    用途：#509 判定 worker 内 KV 分配 device 实值 + lazy 为何未命中
    （hits=0 既可能是 device 非 npu，也可能是 env 未传到 worker）；
    #513 定位 40GiB VMA（P rss 13G / D 9G）：扩到 empty/ones/full 抓分配者。
    ★对"大块数 empty"额外采一次调用栈（每 pid 首个），定位其宿主分配点。
    """
    import os as _os
    p = _os.environ.get("MOCK_KV_LAZY_LOG", "")
    if not p:
        return
    try:
        shape = _log_shape(args, kwargs)
        dev = kwargs.get("device")
        devs = str(getattr(dev, "type", dev))
        with open(p, "a", encoding="utf-8") as f:
            f.write("OBS|%s|pid=%d|was_npu=%s|lazy=%s|device=%s|shape=%s|dtype=%s\n" % (
                name, _os.getpid(), was_npu, lazy, devs, shape, kwargs.get("dtype")))
        pid = _os.getpid()
        # ★#568（诊断）：把 stack 采样条件从「3 维且首维≥1000 的 empty」放宽到
        #   「任何 ≥1GiB 的分配」，每 pid 最多 8 条 —— 用于定位 smaps 里那批
        #   **日志记不到来源**的匿名大块（8GB/3GB/2GB…，既非 KV 也非权重）。
        #   只在 MOCK_KV_LAZY_LOG 开启时生效，不影响判据。
        if shape:
            numel = 1
            for s in shape:
                numel *= int(s)
        else:
            numel = 0
        _itemsz = _dtype_itemsize(kwargs.get("dtype"))
        if (numel * _itemsz >= (1 << 30)
                and len(_OBS_STACK_DONE.get(pid, ())) < 8
                and (pid, name) not in _OBS_STACK_SEEN):
            _OBS_STACK_SEEN.add((pid, name))
            _OBS_STACK_DONE.setdefault(pid, set()).add(len(_OBS_STACK_DONE[pid]))
            import traceback as _tb
            frames = []
            for fr in _tb.extract_stack()[-18:-1]:
                frames.append("%s:%d %s" % (
                    fr.filename.split("/site-packages/")[-1].split("/")[-1],
                    fr.lineno,
                    getattr(fr, "function", None) or getattr(fr, "name", "?")))
            with open(p + ".stack", "a", encoding="utf-8") as f2:
                f2.write("STACK|pid=%d|%s|%s|lazy=%s|shape=%s| %s\n" % (
                    pid, name, kwargs.get("dtype"), lazy, shape, " <- ".join(frames)))
    except Exception:  # noqa: BLE001 - 诊断日志失败忽略
        pass


def _patch_tensor_factory() -> None:
    """包装张量工厂族：改写 ``device="npu"`` + 去掉 ``pin_memory=True``。

    ★两类问题的共同落点都是**工厂函数参数**：

    ① ``device="npu"`` / ``torch.device("npu")``（真源码 2 处字面量：
      `attention_v1.py:422`、`fused_moe.py:435`）——
      不补则 `RuntimeError: PyTorch is not linked with support for npu devices`。
      只改写**解析结果确为 npu** 的 device；``device=<变量>`` 若变量是 cpu
      则**原样传递**（避免干扰真语义）。

    ② ``pin_memory=True``（F11，2026-09-20 容器内实测暴露）——
      C++ 侧 `at::getAccelerator()` 判定"谁提供 pinned memory"，
      无真 NPU 时抛
      ``Please register PrivateUse1HooksInterface ...``。
      ★该路径**不走** `torch._C._get_accelerator()`（F9 已补且实测生效），
      是 C++ 内部直调 ⟹ 唯一 Python 落点就是**工厂参数**。

    ★为什么覆盖整族而不只 `torch.tensor`：真源码**两条不同的调用面**
    都会撞上 ——
    - `logits_processor/builtin.py:231` `torch.tensor(..., pin_memory=...)`
    - `logits_processor/builtin.py:29` `torch.zeros(..., pin_memory=...)`
    （先修 `tensor` 后立刻在 `zeros` 上再撞一次，实测）。

    ★幂等：逐个函数查 `_mock_npu_wrapped` 标记（守卫被重置也不会嵌套包装）。
    """
    global _TENSOR_FN_PATCHED
    if _TENSOR_FN_PATCHED:
        return
    import torch

    for name in _FACTORY_FNS:
        orig = getattr(torch, name, None)
        if orig is None or getattr(orig, "_mock_npu_wrapped", False):
            continue

        def _make(orig_fn, fname):
            def _patched(*args, **kwargs):
                was_npu = False
                if "device" in kwargs:
                    dev = kwargs["device"]
                    if _is_npu_device(dev):
                        was_npu = True
                    kwargs["device"] = _resolve_npu_device(dev)
                _drop_pin_memory(kwargs)  # F11：C 侧 PrivateUse1 拦截
                # TorchDynamo / torch.compile tracing uses FakeTensors without host data_ptr:
                # bypass KV-lazy/shared-buffer/mark_npu_semantic/ksm side effects during compile.
                if hasattr(torch, "compiler") and torch.compiler.is_compiling():
                    return orig_fn(*args, **kwargs)
                # 档1 KV 半记账（2026-10-26）：KV cache 超大 `torch.zeros(device="npu")`
                #   不预清零（torch.empty 惰性、物理按写分配；mock 前向不写 KV ⟹ 物理≈0，
                #   shape/dtype/device 仍完全一致）。结构性判据 = device='npu' 工厂 +
                #   大操作阈值（CLAUDE.md 硬约束③）。`MOCK_KV_LAZY=1` 默认开；0 关。
                #   ★`fname` 用**默认参数绑定**（非闭包捕获循环变量 `name`——late-binding
                #   会让所有工厂包装共享循环终值 "full_like"，lazy 结构性失效）。
                kv_big = _kv_lazy_is_large(fname, args, kwargs)
                # lazy 命中三条件（其一即可）：① device=npu 大 zeros（KV 主体，MOCK_KV_LAZY）
                #   ② device=cpu 大 zeros（offload CPU 池等，MOCK_KV_LAZY_CPU —— 主人
                #      2026-10-26「空数据+不校验 CPU/内存执行→压缩」原则）。
                lazy_pick = (
                    fname in ("zeros", "zeros_like") and kv_big
                    and ((was_npu and _kv_lazy_enabled())
                         or ((not was_npu) and _kv_lazy_cpu_enabled()
                             and _factory_device_is_cpu(kwargs)))
                )
                if lazy_pick:
                    # ★#514 统一缓冲区（主人 2026-10-27「传输用统一一个缓冲区代替」）：
                    #   只对 KV 数据面（was_npu 大 zeros）生效——offload CPU 池（真搬
                    #   写字节）保持逐块 lazy 不混入共享块，避免循环复用覆盖换出内容。
                    #   共享块一次虚拟映射、物理按写 = 0（mock 前向不写 KV ⟹ 内容无人
                    #   消费/校验，正是主人确认的判据）。shape/dtype/stride 全真。
                    r = None
                    if _kv_shared_enabled() and was_npu:
                        r = _kv_shared_alloc(fname, args, {k: _v for k, _v in kwargs.items()})
                    if r is None:
                        # 兜底（_kv_shared_alloc 拒收 或 非 was_npu 逐块 lazy）：`zeros_like`
                        # 首参是 Tensor，不能拼 `torch.empty(t)`（C48-SMG 1:1 profile 下的
                        # `npu_swiglu → _zeros_like` 即中招：TypeError size 必须 tuple）⟹
                        # 按型式分流：_like 用 empty_like 对齐 ref.shape/dtype，其余用 empty。
                        if fname.endswith("_like"):
                            ref = args[0] if args else kwargs.get("input")
                            kw = {k: _v for k, _v in kwargs.items()
                                  if k not in ("input", "size")}
                            if ref is None:
                                r = torch.empty(0, **kw)
                            else:
                                r = torch.empty_like(ref, **kw)
                        else:
                            r = torch.empty(*args, **{k: _v for k, _v in kwargs.items()})
                    _kv_lazy_log(fname, args, kwargs, r.numel() if hasattr(r, "numel") else 0)
                else:
                    r = orig_fn(*args, **kwargs)
                # 观察：大 factory 全记（device 实值/lazy 与否），#509 排障 + #513 定位
                #   40GiB VMA（P rss 13G / D 9G，非 zeros ⟹ 扩到 empty/ones/full 抓分配者）
                if kv_big and fname in _FACTORY_FNS:
                    _observe_big_zeros(fname, args, kwargs, was_npu,
                                       lazy=lazy_pick)
                # ★2026-10-20（任务 #407）：`device="npu"` 工厂产物 = 真机 NPU
                #   张量（如 RoPE 的 `arange(device=npu)`）⟹ 登记「NPU 语义」，
                #   消费它的裸 torch 大算子经 `std_op_npu_guard` 拦截（docs/50-44）。
                if was_npu and hasattr(r, "untyped_storage"):
                    try:
                        from mock_torch_npu import std_op_npu_guard as _stdnpug
                        _stdnpug.mark_npu_semantic(r)
                    except Exception:  # noqa: BLE001 - 守卫缺位不阻断工厂
                        pass
                # #568 收尾：大块（workspace / KV 池 / offload CPU 池…）打 MERGEABLE，
                #   让宿主 KSM 合并全零页。失败静默；未开 MOCK_KSM_HINT 时 hint()
                #   首行即返 ⟹ 每次工厂调用只多一次函数进入（可忽略）。
                if _ksm_on():
                    try:
                        from mock_torch_npu import ksm_hint as _ksm
                        _ksm.hint(r)
                    except Exception:  # noqa: BLE001
                        pass
                return r

            _patched._mock_orig = orig_fn  # type: ignore[attr-defined]
            _patched._mock_npu_wrapped = True  # type: ignore[attr-defined]
            return _patched

        setattr(torch, name, _make(orig, name))

    _TENSOR_FN_PATCHED = True