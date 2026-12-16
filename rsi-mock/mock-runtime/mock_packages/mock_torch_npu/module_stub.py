"""B1：``torch_npu`` 模块 stub。

必须在 ``import torch`` **之前**装（本模块不依赖真 torch）。
真 ``torch_npu`` 在 mock 环境永不加载（容器不装 CANN）。

★命名约定（关键）：``_symbols.TORCH_NPU_SYMBOLS`` 里的名字剥离了 ``npu_`` 前缀，
而源码真实调用是 ``torch_npu.npu_add_rms_norm(...)`` —— 装属性时必须补回前缀。
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

from ._symbols import TORCH_NPU_SYMBOLS, torch_npu_attr_name

_WATERMARK_GB = 64.0

# ns 单例缓存：★`torch.npu` 与 `torch_npu.npu` 必须是**同一个对象**
#   （真实 torch_npu 亦如此：它把自己的 `npu` ns 挂给 `torch.npu`）。
#   `mock_torch_npu/__init__.py:46` 也会取 ns ⟹ 两处必须共用，否则
#   `torch.npu.xxx is torch_npu.npu.xxx` 为假，且水位设置会分叉。
_NS_CACHE: Any = None


def get_npu_namespace(watermark_gb: float = 64.0):
    """取得（并缓存）``npu`` 命名空间单例。

    Args:
        watermark_gb: mock 显存水位（GB）。仅在首次创建时生效。

    Returns:
        ``npu_namespace.build()`` 造出的 ns 对象。
    """
    global _NS_CACHE
    if _NS_CACHE is None:
        from . import npu_namespace as _ns_mod

        _NS_CACHE = _ns_mod.build(watermark_gb)
    return _NS_CACHE


def _spec_from_loader(name: str) -> ModuleSpec:
    """构造最小 ModuleSpec（让 importlib 认为该模块有 spec）。"""
    return ModuleSpec(name, loader=None)


def _make_stub(name: str) -> MagicMock:
    """默认 stub：可调用、可当属性访问（返回 shape 推导值交由 C1/B3 覆写）。

    用 ``MagicMock`` 而非纯 lambda：源码里有 ``torch_npu.npu_*.attr`` 形式的
    属性链访问与返回值再调用，MagicMock 可无限链式承接。
    """
    stub = MagicMock(name=f"torch_npu.{name}")
    return stub


def _make_nested_module(dotted: str, *symbols: str) -> ModuleType:
    """造 ``torch_npu`` 下的嵌套子模块（并注册进 ``sys.modules``）。

    ★为什么要造**真 ModuleType**（而非把路径塞成 MagicMock 属性链）：
    真源码用的是 ``from torch_npu.op_plugin.atb._atb_ops import X`` 这样的
    **多级 import 语句**，解释器会逐级 `import_module` 并在 `sys.modules` 里
    查找 ``torch_npu.op_plugin.atb._atb_ops`` 这个**全名**；
    MagicMock 属性链**不参与 import 系统**，`from ... import` 仍会 ModuleNotFoundError。

    Args:
        dotted: 子模块全名（如 ``torch_npu.profiler``）。
        symbols: 该模块需暴露的符号名（一律用 ``MagicMock``，可链式承接调用）。

    Returns:
        造好并已注册的子模块。
    """
    mod = ModuleType(dotted)
    mod.__spec__ = _spec_from_loader(dotted)
    for sym in symbols:
        setattr(mod, sym, MagicMock(name=f"{dotted}.{sym}"))
    sys.modules[dotted] = mod
    # 逐级挂到父模块上（否则 `torch_npu.op_plugin.atb._atb_ops` 的中间层缺失）
    parts = dotted.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        child_name = parts[i]
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = ModuleType(parent_name)
            parent.__spec__ = _spec_from_loader(parent_name)
            parent.__path__ = []  # type: ignore[attr-defined]
            sys.modules[parent_name] = parent
        setattr(parent, child_name, mod)
    return mod


def install(watermark_gb: float = 64.0) -> None:
    """塞 ``sys.modules['torch_npu']`` 及其子模块。

    顺序依据（doc 37 §1 A1 步 2.1）：本函数**不 import torch**，故必须最早调用；
    ``patch_torch``（步 2.3）依赖真 torch 对象，故在其后。

    Args:
        watermark_gb: mock 显存水位（GB），透传给 B4。
    """
    global _WATERMARK_GB
    _WATERMARK_GB = watermark_gb

    torch_npu = ModuleType("torch_npu")
    torch_npu.__spec__ = _spec_from_loader("torch_npu")
    torch_npu.__path__ = []  # type: ignore[attr-defined]  # 声明为包，允许子模块 import
    torch_npu._mock_stub = True  # type: ignore[attr-defined]

    # --- 子模块（真包里的嵌套路径，vllm-ascend 会 import）---
    c_mod = ModuleType("torch_npu._C")
    c_mod.__spec__ = _spec_from_loader("torch_npu._C")
    dist_c10d = ModuleType("torch_npu._C._distributed_c10d")
    dist_c10d.__spec__ = _spec_from_loader("torch_npu._C._distributed_c10d")
    mp_mod = ModuleType("torch_npu.multiprocessing")
    mp_mod.__spec__ = _spec_from_loader("torch_npu.multiprocessing")
    mp_red = ModuleType("torch_npu.multiprocessing.reductions")
    mp_red.__spec__ = _spec_from_loader("torch_npu.multiprocessing.reductions")

    # ★`torch_npu.op_plugin.atb._atb_ops`：`worker/worker.py:28` **模块级**
    #   `from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions`
    #   ⟹ 缺则 import 期 ModuleNotFoundError（:117 在 worker 初始化时调用它）
    atb_ops = _make_nested_module(
        "torch_npu.op_plugin.atb._atb_ops", "_register_atb_extensions")
    # ★`torch_npu.profiler`：`worker/worker.py:29`
    #   `from torch_npu.profiler import dynamic_profile as dp`（:618 调 `dp.step()`）
    #   以及 `profiler/torch_npu_profiler.py` 的 `_ExperimentalConfig` /
    #   `ExportType` / `ProfilerLevel` / `AiCMetrics` / `profile` /
    #   `ProfilerActivity` / `tensorboard_trace_handler`（全走 MagicMock 承接）
    profiler = _make_nested_module(
        "torch_npu.profiler", "dynamic_profile", "_ExperimentalConfig",
        "ExportType", "ProfilerLevel", "AiCMetrics", "profile",
        "ProfilerActivity", "tensorboard_trace_handler")
    # ★`torch_npu._inductor`：`import torch_npu._inductor` 形式（§用点见
    #   `vllm_ascend` 图编译相关代码；只需符号存在）
    inductor = _make_nested_module("torch_npu._inductor")

    c_mod._distributed_c10d = dist_c10d
    mp_mod.reductions = mp_red
    torch_npu._C = c_mod
    torch_npu.multiprocessing = mp_mod
    torch_npu.profiler = profiler
    torch_npu._inductor = inductor

    # ★`torch_npu.npu`：**同一个** ns 对象（真实 torch_npu 亦如此——它把自己
    #   的 `npu` ns 挂给 `torch.npu`，两边是同一对象）。
    #   `vllm_ascend` 有 20+ 处直接写 `torch_npu.npu.*`：
    #   `utils.py:514,536,545,552,559` `torch_npu.npu.Stream()`、
    #   `utils.py:850` `torch_npu.npu.get_soc_version()`、
    #   `register_custom_ops.py:127,139` `torch_npu.npu.current_stream()`、
    #   `fused_moe/comm_utils.py:42,43` `torch_npu.npu.Stream/stream` 等。
    #   ★若只挂 `torch.npu` 而漏 `torch_npu.npu` ⟹ 首个用点即
    #   `AttributeError: module 'torch_npu' has no attribute 'npu'`
    #   （容器内 WorkerProc 初始化实测，本机无真 vllm-ascend ⟹ 不外显）。
    torch_npu.npu = get_npu_namespace(_WATERMARK_GB)

    # --- 运行时常量（真值语义，非 MagicMock —— 上层会读值做判断）---
    # ★F16（2026-09-20）：``npu_format_cast`` **不能是 MagicMock** —— 真源码多处
    #   把它**赋值给张量的 .data**（`w8a8_dynamic.py:149`
    #   `layer.weight.data = maybe_trans_nz(layer.weight.data)`、
    #   `fused_moe.py:129,130`），MagicMock 返回值直接触发
    #   ``TypeError: Variable data has to be a tensor, but got MagicMock``；
    #   另有 `mla_v1.py:926,1028,1049` 在返回值上继续做 `.T` 等张量操作。
    #   ⟹ **返回值必须是真张量**：mock 不做格式转换 ⟹ 直通返回入参
    #   （与 `torch.npu.npu_format_cast` 用**同一实现**，两处逐字一致）。
    from .npu_namespace import _make_format_cast

    torch_npu.npu_format_cast = _make_format_cast()
    torch_npu.npu_current_device = lambda: 0
    torch_npu.npu_set_device = lambda dev=None: None
    torch_npu.npu_synchronize = lambda: None
    torch_npu.npu_available = lambda: True
    torch_npu.__version__ = "2.1.0.post13-mock"
    # B14 断言点：model_runner_v1.py:346 用 getattr(torch_npu, "bfloat16")
    # ★本函数不 import torch（必须在 torch 之前装）；若 torch 已在 sys.modules 则顺带取，
    #   否则留 None，待 patch_torch（步 2.3，torch 已就绪）补齐。
    _torch = sys.modules.get("torch")
    torch_npu.bfloat16 = getattr(_torch, "bfloat16", None) if _torch is not None else None

    # --- 54 符号批量 stub（★补 npu_ 前缀）---
    for bare in TORCH_NPU_SYMBOLS:
        attr = torch_npu_attr_name(bare)
        if not hasattr(torch_npu, attr):
            setattr(torch_npu, attr, _make_stub(attr))

    # --- 跨版本自动兜底：记录并承接新版 vllm-ascend / SGLang-NPU 新增的 torch_npu.npu_* / atb_* 算子 ---
    torch_npu._auto_stubbed_ops = []  # type: ignore[attr-defined]

    def _auto_npu_op_getattr(name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if not name.startswith(("npu_", "_npu_", "atb_", "_atb_")):
            raise AttributeError(f"module 'torch_npu' has no attribute {name!r}")
        if name not in torch_npu._auto_stubbed_ops:
            torch_npu._auto_stubbed_ops.append(name)

        def _fallback_op(*args: Any, **kwargs: Any) -> Any:
            if "moe_distribute_dispatch" in name or "moe_distribute_combine" in name or "all_to_all" in name:
                try:
                    from mock_hcom import collective_parity as _cv9
                    if _cv9.is_active():
                        _cv9.record_collective(
                            name,
                            group=kwargs.get("group_ep") or kwargs.get("group") or "ep",
                            default_group="ep",
                        )
                except Exception:  # noqa: BLE001
                    pass
            if "out" in kwargs and kwargs["out"] is not None:
                return kwargs["out"]
            _t = sys.modules.get("torch")
            if _t is not None:
                for a in args:
                    if isinstance(a, _t.Tensor):
                        return a.clone()
                for v in kwargs.values():
                    if isinstance(v, _t.Tensor):
                        return v.clone()
            return None

        _fallback_op.__name__ = name
        _fallback_op._auto_stubbed = True  # type: ignore[attr-defined]
        setattr(torch_npu, name, _fallback_op)
        return _fallback_op

    torch_npu.__getattr__ = _auto_npu_op_getattr  # type: ignore[method-assign]

    # --- 注册进 sys.modules ---
    sys.modules["torch_npu"] = torch_npu
    sys.modules["torch_npu._C"] = c_mod
    sys.modules["torch_npu._C._distributed_c10d"] = dist_c10d
    sys.modules["torch_npu.multiprocessing"] = mp_mod
    sys.modules["torch_npu.multiprocessing.reductions"] = mp_red

    _populate_distributed_c10d(dist_c10d)
    _populate_c(c_mod)


def _populate_distributed_c10d(mod: ModuleType) -> None:
    """填充 ``torch_npu._C._distributed_c10d`` 的常用符号。

    ★``ProcessGroupHCCL`` 必须带 **``Options`` 嵌套类**（真 torch_npu 的
    ``ProcessGroupHCCL.Options`` 是 pybind 嵌套类型）：
    - `vllm_ascend/utils.py:1092` ``options = ...ProcessGroupHCCL.Options()``
    - `netloader/netloader_pg.py:122` ``isinstance(pg_options, ...ProcessGroupHCCL.Options)``
      ⟹ ``isinstance`` 的第二个参数**必须是类型**（不能是 MagicMock 实例，
      否则 ``TypeError: isinstance() arg 2 must be a type``）
    - `netloader_pg.py:130` ``ProcessGroupHCCL(prefix_store, group_rank, group_size, pg_options)``
    ★缺 ``Options`` 时容器内实测报
    ``AttributeError: type object 'ProcessGroupHCCL' has no attribute 'Options'``。

    ★构造 ``ProcessGroupHCCL(...)`` 时返回 **`mock_hcom.dist_backend` 造的
    `ProcessGroup` 子类实例**（★2026-09-20 F12 修正：原先裸返
    `ProcessGroup(rank, size)`，它**挂不了** `get_hccl_comm_name`
    —— pybind `ProcessGroup` 实例**无 `__dict__`**（实测）⟹ 真源码
    `_get_backend(...).get_hccl_comm_name()` 必 `AttributeError`。
    改走与 `_hccl_creator` **同一载体工厂**，两处行为逐字一致）。
    """
    mod._get_default_group = MagicMock(name="_get_default_group")

    class _HCCLOptions:
        """``ProcessGroupHCCL.Options`` 替身（可实例化、可被 isinstance 判定）。"""

        def __init__(self, *args, **kwargs) -> None:
            self.timeout = None
            self.hccl_config = {}

    class ProcessGroupHCCL:
        """``ProcessGroupHCCL`` 替身：可 ``isinstance`` 判定 + 可构造。

        `netloader_pg.py:130` 用它构造 backend；返回**带 HCCL 方法面的
        `ProcessGroup` 子类实例**（torch 走 `issubclass(type(x), ProcessGroup)`
        直接采用出口；★方法面见 `mock_hcom/dist_backend.py::_hcomm_methods`）。
        """

        Options = _HCCLOptions

        def __new__(cls, *args, **kwargs):
            # 第 1/2 个位置参数是 store/rank（真契约），此处只取 rank
            store = args[0] if len(args) > 0 else kwargs.get("store")
            rank = args[1] if len(args) > 1 else kwargs.get("rank", 0)
            size = args[2] if len(args) > 2 else kwargs.get("size", 1)
            timeout = args[3] if len(args) > 3 else kwargs.get("timeout")
            try:
                from mock_hcom.dist_backend import make_hccl_group

                return make_hccl_group(store, int(rank), int(size), timeout)
            except Exception:  # pragma: no cover - mock_hcom 不在场的极端情况
                from torch.distributed import ProcessGroup

                return ProcessGroup(int(rank), int(size))

    mod.ProcessGroupHCCL = ProcessGroupHCCL
    mod._HCCLOptions = _HCCLOptions


def _populate_c(mod: ModuleType) -> None:
    """填充 ``torch_npu._C`` 的符号（★真契约用点见各 docstring）。

    ★为什么不能用 MagicMock 顶 ``_weak_ref_tensor``：它**有真实语义**
    （返回与原张量共享同一份存储的弱引用张量），
    `vllm_ascend/utils.py:1041-1050` 的 ``weak_ref_tensor()`` 直接转发它，
    且 `acl_graph.py:215-224` 用其返回值当**图的输出**（拿错会丢数据）
    ⟹ 用 torch 原生等价实现（**空张量视图**：共享 storage 但不持有原张量引用）。
    """
    # `acl_graph.py:296` 模块级 class body 求值类型注解
    #   handles: dict[int, list[torch_npu._C._NPUTaskGroupHandle]]
    #   ⟹ 取不到属性即 import 期 AttributeError（本机无 vllm_ascend ⟹ 不外显）
    mod._NPUTaskGroupHandle = type("_NPUTaskGroupHandle", (), {})
    # `utils.py:1092` / `netloader_pg.py:122` 取 `_distributed_c10d` 属性
    mod._distributed_c10d = sys.modules["torch_npu._C._distributed_c10d"]
    mod._weak_ref_tensor = _weak_ref_tensor
    # ★F40（2026-09-21 容器内实测暴露）：triton 的 ascend backend 在
    #   **每次 kernel launch** 取当前 stream：
    #   `triton/backends/ascend/backend_register.py:281-286`
    #   `from torch_npu._C import _npu_getCurrentRawStream[NoWait]`
    #   调用链：`block_table.py:165` `_compute_slot_mapping_kernel[(n,)](...)`
    #   → `triton/runtime/jit.py:572` `driver.active.get_current_stream(device)`
    #   → 上述 import。★缺符号时 `ImportError: cannot import name ...`
    #   直接打死 engine core（容器内实测 `/tmp/f48_tp2.log:638`）。
    #   ★语义：返回值是 **rtStream_t（CANN 原始 stream 句柄，整数）**，
    #   triton 只用它做 launch 参数传递、mock 下无真硬件 ⟹ 返稳定假句柄即可
    #   （对齐 C10：不映射物理资源）。
    mod._npu_getCurrentRawStream = _get_current_raw_stream
    mod._npu_getCurrentRawStreamNoWait = _get_current_raw_stream


def _get_current_raw_stream(device: Any = None) -> int:
    """当前 NPU stream 的原始句柄（★F40，对齐 ``torch_npu._C._npu_getCurrentRawStream``）。

    ★真机语义：返回 ``rtStream_t``（CANN 流句柄，指针值）。triton 的 ascend
    backend 把它当 kernel launch 的 stream 参数传给 ``pre_launch``。
    ★mock 语义：不映射物理资源（C10）⟹ 返**稳定的非零整数**（非 0 避免
    某些路径把 0 当"无效句柄/默认流"特判；真机句柄也是非 0 指针）。
    """
    return 1


def _weak_ref_tensor(tensor: Any) -> Any:
    """弱引用张量（对齐 ``torch_npu._C._weak_ref_tensor``）。

    ★契约：返回**与原张量共享同一份数据**的新张量，但不把原张量钉在内存里。
    ★实现（纯 Python 等价）：``tensor.view(tensor.shape)`` 造共享 storage 的视图，
    再丢弃对入参的引用 —— 原张量若无其他引用即可被回收，而 storage 仍存活。
    真实 torch_npu 走 C 侧 ``_weak_ref_tensor``；此处语义等价（非 mock 值）。
    """
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            out = tensor.view(tensor.shape)
            tensor.data = torch.Tensor()  # 断开原张量的 data 绑定（防其被视图钉住）
            return out
    except Exception:  # noqa: BLE001 - 桥接失败时原样返回（调用方仍有合法张量）
        pass
    return tensor


def get_module() -> Any:
    """返回已装的 ``torch_npu`` 模块（未装则报错）。"""
    if "torch_npu" not in sys.modules:
        raise RuntimeError("torch_npu stub 未安装；请先调用 mock_torch_npu.install()")
    return sys.modules["torch_npu"]