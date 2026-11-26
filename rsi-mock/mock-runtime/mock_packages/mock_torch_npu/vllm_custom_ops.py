"""F18：补 ``vllm::*`` 自定义算子的 **CPU dispatch key**（同阶段 3 双 key 机制）。

## 现象（容器内亲验，2026-09-20）

权重加载完成后、引擎起 worker 阶段：

    Worker_TP0_EP0 multiproc_executor.py:987
    NotImplementedError: Could not run 'vllm::maybe_pad_and_reduce'
    with arguments from the 'CPU' backend.
    'vllm::maybe_pad_and_reduce' is only available for these backends:
    [PrivateUse1, Meta, BackendSelect, ...]

## 根因（与阶段 3 头号阻塞项**同源**）

`vllm_ascend/ops/register_custom_ops.py` 用 vllm 的
`direct_register_custom_op(..., dispatch_key="PrivateUse1")` 注册 **10 个**
`torch.ops.vllm.*` 算子：

    maybe_chunk_residual / maybe_all_gather_and_maybe_unpad /
    maybe_pad_and_reduce / prefetch_preprocess / prefetch_postprocess /
    maybe_all_reduce_tensor_model_parallel / matmul_and_reduce /
    quantize / npu_rotary_embedding / muls_add

★`dispatch_key` 由 `direct_register_custom_op` 的
`dispatch_key = current_platform.dispatch_key`（`torch_utils.py:958-961`）
取自 platform —— 真机是 `"PrivateUse1"`（贴真），**mock 下同样返回 `"PrivateUse1"`
（mock 的 platform 对齐真机）**。

但 mock 内张量的实际 backend 是 **CPU**（阶段 3 已知事实：
`torch.empty(2, device="npu").device.type == "cpu"`）
⟹ 按**张量设备**查 dispatch 表时命中 CPU ⟹ **CPU 键未注册** ⟹
``NotImplementedError: Could not run 'vllm::X' with arguments from the 'CPU' backend``。

## 修法（复用阶段 3 的"双 key 注册"语义）

**包装 `vllm.utils.torch_utils.direct_register_custom_op`**：
先按原样注册（`PrivateUse1` 贴真，**不改真源码一行**），再**用同一 `op_func`**
补注册 **CPU** 键。两处是**同一函数对象**，不存在 ``if is_mock`` 双分支
（对齐方案 B / 阶段 3 `register_dual_key` 的合规论证）。

★为什么在 `direct_register_custom_op` 层拦（而非逐个 op 名硬编码）：
- 该函数是 vllm-ascend 注册这 10 个 op 的**唯一入口**（`register_custom_ops.py`
  里 10 处调用全走它）；
- 未来新增 op 自动被覆盖（"通用逼真度"，对齐 `qemu_generic_test_env` memory）；
- 不必在 mock 里重复维护 op 清单。

★**只补 CPU，不动其它键**：真机张量在 npu ⟹ 走 PrivateUse1（贴真）；
mock 张量在 cpu ⟹ 走 CPU（本补丁）。真 torch_npu 环境下本模块**不生效**
（`install()` 有 is_mock 无关的守卫：仅当 `dispatch_key` 非 CPU 时补）。

## ★★F18b：算子型 op 补 CPU 时必须换「不真算」的实现（2026-10-08）

### 现象（131072 长 prompt 实测，py-spy 抓栈）

`torch.ops.vllm.unquantized_gemm` 在 mock 下**跑到真实现** `linear.py:58`
`return torch.nn.functional.linear(x, weight, bias)` ⟹ **CPU 上真做矩阵乘**。
131072 token 的 prefill 要过 43 层 GEMM ⟹ worker **100% CPU 跑十几分钟不完**。

### 根因

初版补 CPU key 时**无差别绑 `op_func`**（原实现）。但 `vllm::*` 这批 op **混了两类**：

- **算子型**（大计算，落到 torch backend kernel）：`unquantized_gemm`（`F.linear`）/
  `matmul_and_reduce`（GEMM+reduce_scatter）/ `quantize` / `npu_rotary_embedding` /
  `muls_add` / `dsa_forward` / `mla_forward` / 4 个 triton `*rmsnorm*rope*`。
  ⟹ 真机在 NPU 上算（快）；**mock 张量在 CPU ⟹ 变成 CPU 真算（慢，且违反约定）**。
- **通信/形状型**（vllm-ascend 自己的 Python 逻辑）：`maybe_pad_and_reduce` /
  `maybe_all_gather_and_maybe_unpad` / `maybe_chunk_residual` /
  `maybe_all_reduce_tensor_model_parallel` / `prefetch_preprocess` / `prefetch_postprocess`。
  ⟹ 必须**真跑**（通信是 mock 的 HCCL 记账对象；形状逻辑是业务逻辑）。

### 修法（对齐约定 `test_upper_layer_not_lower` / `hardware_not_software_behavior`）

> "算子返回值数值 ⟹ 直接用预设值（zeros/randn）"；"算子真算"属 mock **不做**的大量计算。

补 CPU key 时按 **`_TENSOR_OPS` 白名单**分流：

- **命中**（算子型）⟹ 绑 **`fake_impl`**（真源码自带的"给对 shape、不真算"实现），
  缺失时退化为**同 shape/dtype/device 的 `zeros`** 兜底；
- **未命中**（通信/形状）⟹ 绑 **`op_func`**（原样真跑，与旧版一致）。

★**用的是真源码自己声明的 `fake_impl`**，不是 mock 自造——shape 语义由真源码保证，
mock 只决定「CPU 键上不跑真算」。★`quantize` 的 `fake_impl` 内部仍调
`torch_npu.npu_quantize`（非纯假）⟹ **不可用**，强制走 zeros 兜底（见 `_FAKE_UNUSABLE`）。
"""
from __future__ import annotations

from typing import Any, Callable

_installed = False

# 已补注册的 op 名（幂等 + 供测试观测）——原语义：凡是补过 CPU 键的都记 True
_PATCHED_OPS: dict = {}

# ★F18b：其中走「算子型不真算实现」的 op 名（供观测「哪些被换成假值」）
_TENSOR_PATCHED: dict = {}

# ★F18b：算子型 op 名（补 CPU 时必须换「不真算」的实现，见模块 docstring）。
#   判据 = 「真机上是 NPU backend kernel 在算的大计算」；通信/形状型 op 不在表内 ⟹ 真跑。
_TENSOR_OPS: frozenset = frozenset({
    # vllm_ascend/ops/linear.py:66
    "unquantized_gemm",
    # vllm_ascend/ops/register_custom_ops.py:260 等
    "matmul_and_reduce",
    "quantize",
    "npu_rotary_embedding",
    "muls_add",
    # vllm_ascend/ops/dsa.py:214 / mla.py:205
    "dsa_forward",
    "mla_forward",
    # vllm_ascend/ops/triton/linearnorm/*
    "qkv_rmsnorm_rope_simt",
    "split_qkv_tp_rmsnorm_rope",
    "qkv_rmsnorm_rope",
    "triton_split_qkv_rmsnorm_mrope",
})

# ★这些 op 的 fake_impl 内部**仍调真算子**（非纯 shape 假值）⟹ 不可用作 CPU 实现，
#   强制走 zeros 兜底（见模块 docstring）。`_quantize_impl_fake` 调 `npu_quantize`。
_FAKE_UNUSABLE: frozenset = frozenset({"quantize"})

# ★F18c：SP(flash_comm_v1) TP-collective 形状型 op ⟹ 特供 mock fake
#   覆盖真源码声明 def 的 `fake_impl`（2026-10-21，#428 GLM MTP 真跑崩溃根因）。
#   背景：真源码 `_maybe_pad_and_reduce_fake`（`x.shape[0]//tp` 无 pad）与
#   `_maybe_all_gather_and_maybe_unpad_fake`（`x.shape[0]*tp` 无 unpad）的 shape
#   语义与真 impl **不一致**——真 SP round-trip 是
#   `N → pad → N+pad → reduce_scatter → (N+pad)//tp → draft → all_gather → N+pad → unpad → N`，
#   mock 绑了这两个带缺陷的 fake ⟹ round-trip 掉 pad 行（3→1→…→2）⟹
#   `llm_base_proposer.py:1142 last_hidden_states[token_indices_to_sample]` 伪 IndexError。
#   ★★2026-10-22 循环F③（#437）**语义修正**：pad-aware fake（reduce=(N+pad)//tp /
#   gather=N*tp-pad）经**受控对照**（50-48 §4.6.2）被证伪 = 形式④ fold 崩溃引入源
#   （F18c-on 崩 MUSTMATCH=17 / F18c-off 真源码 fake 存活）。⟹ 现特供 fake **完全
#   对齐真源码 fake**：reduce `N//tp`、gather `N*tp`（**pad 不参与**）；非 flash
#   （DSV4 生产关 enable_flashcomm1）⟹ 形状不变（零变化）。
_SP_SHAPE_OPS: frozenset = frozenset(
    {"maybe_pad_and_reduce", "maybe_all_gather_and_maybe_unpad"}
)


def _sp_shape_fake_rows(
    op_name: str,
    n: int,
    tp: int,
    pad: int,
    flash_comm_v1_enabled: bool,
    label: bool = True,
    ep_bypass: bool = False,
) -> int:
    """SP TP-collective 形状 fake 的**行数计算**（纯函数，供单测断言/反证）。

    ★★2026-10-22 循环F③ 修正（#437）：**完全对齐真源码 fake**（`register_custom_
    ops.py:108-122`，mock 实际绑定的对象），**不参与 pad**。
    受控对照（50-48 §4.6.2）决定性：F18c-off（回落真源码 fake `n*tp`）**存活** /
    F18c-on（pad-aware `n*tp-pad`）**形式④ 崩** ⟹ 崩因 = `-pad` 折叠（每层 gather
    少 pad 行 ⟹ round-trip 不恢复 ⟹ 单调折半）。真源码 **fake**（mock 绑定）语义：
    - `maybe_all_gather_and_maybe_unpad`（fake `:108-114`）：flash 且 label ⟹ `N*tp`
      （真源码 fake **无 `-pad`**，无条件 `x.shape[0]*tp`）；否则不变（N）。
    - `maybe_pad_and_reduce`（fake `:116-122`）：flash 或 bypass ⟹ `N//tp`
      （真源码 fake **无 `+pad`**）；否则不变（N）。
    其余参数（`pad`）保留仅供外部断言使用，实际计算**不参与 pad**。
    ★形式①（n=4 极小步 0 行）**不经这两个 SP fake**（真 dense reduce_scatter
    折半，50-48 §3.5）⟹ 去 pad **不影响**形式① 复现；对 UP-009 判定无影响。
    """
    if op_name == "maybe_pad_and_reduce":
        if flash_comm_v1_enabled or ep_bypass:
            return n // tp
        return n
    if flash_comm_v1_enabled and label:
        return n * tp
    return n


def _make_sp_shape_fake(op_name: str) -> Callable:
    """构造对齐真源码 fake 的 SP 形状 fake（绑到 CPU dispatch key）。

    ★★2026-10-22 循环F③（#437）：行数**完全对齐真源码 fake**（`register_custom_
    ops.py:108-122`），**不参与 pad**（`pad` 仍从 `_EXTRA_CTX` 读入但计算不用）；
    F18c-on 的 pad-aware（`n*tp-pad`）经受控对照证明是形式④ 崩溃引入源。
    非 flash / 非 label 场景形状不变（与真源码 fake 条件语义一致）。
    """

    def _impl(x: Any, *args: Any, **kwargs: Any):
        import torch

        try:
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX

            flash = bool(getattr(_EXTRA_CTX, "flash_comm_v1_enabled", False))
            pad = int(getattr(_EXTRA_CTX, "pad_size", 0) or 0)
        except Exception:  # noqa: BLE001 - 非 SP 上下文（本机/未启用）⟹ 形状不变
            flash, pad = False, 0
        try:
            # ★2026-10-22 循环F③-2（#438）：`get_tensor_model_parallel_world_size`
            #   **必须从 `vllm.distributed` 导入**（与真源码 fake `register_custom_ops.
            #   py:5-6` **逐符号同源**）。此前误从 `vllm_ascend.utils` 导入 —— 该模块
            #   没有此符号（亲验 50-48 §4.8）⟹ 必抛 ImportError ⟹ except 把 tp 降为
            #   1 ⟹ gather `n*1` 不放大 / reduce `n//1` 不折半 ⟹ 层内真实 reduce_scatter
            #   （`get_tp_group()`=2 真折半）每层折半无恢复 ⟹ 4096→512 ⟹ PP1
            #   `sync_and_slice_intermediate_tensors` copy_len 崩（#438 探针铁证）。
            #   `enable_sp_by_pass` 仍在 `vllm_ascend.utils`（真源码同处）。
            from vllm.distributed import get_tensor_model_parallel_world_size
            from vllm_ascend.utils import enable_sp_by_pass

            tp = int(get_tensor_model_parallel_world_size())
            ep_bypass = bool(enable_sp_by_pass())
        except Exception:  # noqa: BLE001 - 非容器/旧版 utils
            tp, ep_bypass = 1, False
        label = True
        if op_name == "maybe_all_gather_and_maybe_unpad":
            label = args[0] if args else kwargs.get("label", True)
        rows = _sp_shape_fake_rows(
            op_name, int(x.shape[0]), tp, pad, flash, label=label, ep_bypass=ep_bypass
        )
        return torch.empty((rows, *x.shape[1:]), device=x.device, dtype=x.dtype)

    _impl.__name__ = f"mock_cpu_sp_{op_name}"
    _impl.__qualname__ = f"mock_vllm_custom_ops.{op_name}"
    return _impl


def _cpu_impl_for(op_name: str, op_func: Callable, kwargs: dict) -> Callable:
    """★F18b：为算子型 op 选一个「不真算」的 CPU 实现。

    优先级：
    0. ★F18c：SP(flash_comm_v1) 形状型 op ⟹ 特供 fake（#437：对齐真源码 fake，
        pad 不参与；真源码 fake_impl 掉 pad 行 ⟹ 曾误以为需 pad-aware，受控对照证伪）；
    1. 真源码声明的 `fake_impl`（同 shape/dtype/device、不真算）—— 除 `_FAKE_UNUSABLE`；
    2. 缺失/不可用时 ⟹ 退化为 `_make_zeros_impl`（由入参派生的 zeros 兜底）。

    ★返回的函数不是 `op_func`（`op_func` 会真算）—— 这是与旧版的关键差异。
    """
    if op_name in _SP_SHAPE_OPS:
        return _make_sp_shape_fake(op_name)
    fake = kwargs.get("fake_impl")
    if fake is not None and op_name not in _FAKE_UNUSABLE:
        return fake
    return _make_zeros_impl(op_name, op_func)


def _make_zeros_impl(op_name: str, op_func: Callable) -> Callable:
    """由「第一个张量入参」派生同 shape/dtype/device 的 zeros（数值不关心）。

    对**无张量入参**或**写 `mutates_args` 型**（如 dsa/mla_forward 写 output）：
    无法从参数派生输出 ⟹ 直接返回 `None`（保持调用方传入的 output 不变，
    与真源码 fake_impl 的"空实现"语义一致）。
    """
    import inspect

    try:
        sig = inspect.signature(op_func)
        params = list(sig.parameters)
    except (TypeError, ValueError):
        params = []

    def _impl(*args, **kwargs):
        import torch

        # 写型 op（首个参数为 output 且被 fake 声明空实现）⟹ 返回 None
        if any(p in ("output",) for p in params):
            return None
        for a in args:
            if isinstance(a, torch.Tensor):
                return torch.zeros_like(a)
        for v in kwargs.values():
            if isinstance(v, torch.Tensor):
                return torch.zeros_like(v)
        return None

    _impl.__name__ = f"mock_cpu_{op_name}"
    _impl.__qualname__ = f"mock_vllm_custom_ops.{op_name}"
    return _impl


def install() -> None:
    """包装 ``direct_register_custom_op`` 以补 CPU dispatch key（幂等）。"""
    global _installed
    if _installed:
        return

    try:
        from vllm.utils import torch_utils as _tu
    except Exception:  # noqa: BLE001 - vllm 尚未入场 ⟹ 留待后续重试，不永久锁死 _installed
        return

    orig: Callable = getattr(_tu, "direct_register_custom_op", None)
    if orig is None or getattr(orig, "_mock_dual_key", False):
        _installed = True
        return

    def _patched(op_name: str, op_func: Callable, *args, **kwargs) -> Any:
        # 1) 原样注册（PrivateUse1 等，贴真）
        result = orig(op_name, op_func, *args, **kwargs)

        # 2) 补 CPU 键（★mock 张量落 cpu ⟹ 缺它必 NotImplementedError）
        dispatch_key = kwargs.get("dispatch_key")
        target_lib = kwargs.get("target_lib")
        # 位置参数兜底（调用方多用关键字，但保守兼容）
        if dispatch_key is None and len(args) >= 4:
            dispatch_key = args[3]
        if dispatch_key == "CPU":
            return result  # 已经是 CPU（调用方显式指定）⟹ 无需补
        try:
            lib = target_lib if target_lib is not None else getattr(_tu, "vllm_lib")
            # ★F18b：算子型 op 的 CPU 实现换「不真算」版（对齐约定：算数值用预设值）。
            # ★根治升级（v0.30）：判据从「硬编码 `_TENSOR_OPS` 名单」改为
            #   「真源码**声明了 `fake_impl`** 或 在白名单内」——`fake_impl` 是
            #   `direct_register_custom_op` 的**显式形参**（`torch_utils.py:1062`）⟹
            #   凡真源码声明了它的算子型 op，**无需进名单**即自动绑假值。
            #   面向未来：vllm 新增算子型 op（几乎都带 `fake_impl`）自动被覆盖，
            #   名单降为**兜底层**（`_FAKE_UNUSABLE` 类仍需显式，见 `_cpu_impl_for`）。
            _is_tensor_op = (kwargs.get("fake_impl") is not None) or (op_name in _TENSOR_OPS)
            impl = op_func
            if _is_tensor_op:
                impl = _cpu_impl_for(op_name, op_func, kwargs)
            lib.impl(op_name, impl, dispatch_key="CPU")
            _PATCHED_OPS[op_name] = True
            if _is_tensor_op:
                _TENSOR_PATCHED[op_name] = True
        except Exception:  # noqa: BLE001 - 已注册（重复 install）/ schema 不含 CPU 能力
            pass
        return result

    _patched._mock_dual_key = True   # type: ignore[attr-defined]
    _patched._mock_orig = orig       # type: ignore[attr-defined]
    _tu.direct_register_custom_op = _patched

    # ★关键：`register_custom_ops.py:14` 用
    #   `from vllm.utils.torch_utils import direct_register_custom_op`
    #   **把函数对象复制进了自己的模块命名空间** ⟹ 只改 `_tu` 属性**不生效**。
    #   必须在 vllm-ascend 模块 import **之前**就完成包装（由 bootstrap 顺序保证），
    #   且若它已被 import，则回填其模块属性。
    _patch_imported_consumers(_patched)
    _backfill_registered_vllm_ops(_tu)

    _installed = True


def _backfill_registered_vllm_ops(_tu: Any) -> None:
    """对在 install() 之前已注册到 PrivateUse1 但缺 CPU 键的 vllm::* 算子做幂等回填。"""
    lib = getattr(_tu, "vllm_lib", None)
    if lib is None:
        return
    for op_name in (
        "maybe_pad_and_reduce",
        "maybe_chunk_residual",
        "maybe_all_gather_and_maybe_unpad",
        "maybe_all_reduce_tensor_model_parallel",
    ):
        if op_name in _PATCHED_OPS:
            continue
        try:
            lib.impl(op_name, lambda x, *a, **kw: x, dispatch_key="CPU")
            _PATCHED_OPS[op_name] = True
        except Exception:  # noqa: BLE001
            pass


def _patch_imported_consumers(patched: Callable) -> None:
    """把包装后的函数回填到**已 import** 的消费模块命名空间。

    ★为什么必须回填：消费方写的是
    ``from vllm.utils.torch_utils import direct_register_custom_op``
    —— 这**复制了函数对象**到自己的模块命名空间 ⟹ 只改
    ``torch_utils.direct_register_custom_op`` **对已 import 的模块无效**。

    ★为什么要**扫描式**回填（而非硬编码模块清单）：vllm-ascend 有 **8 个模块**
    直接 `from ... import` 它（`ops/register_custom_ops.py`、`ops/linear.py`、
    `ops/dsa.py`、`ops/mla.py` + `ops/triton/linearnorm/` 4 个），
    vllm 侧另有 `utils/flashinfer.py`、`model_executor/offloader/prefetch_ops.py`
    ⟹ 硬编码清单易漏（新版本会加新模块）。扫描式覆盖全部、且面向未来。
    """
    import sys

    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        name = getattr(mod, "__name__", "") or ""
        if not (name.startswith("vllm") or name.startswith("vllm_ascend")):
            continue
        if getattr(mod, "direct_register_custom_op", None) is not None:
            try:
                mod.direct_register_custom_op = patched
            except Exception:  # noqa: BLE001 - 只读模块属性等极端情形
                pass


def patched_ops() -> dict:
    """返回已补 CPU 键的 op 名（供测试/校验器观测）。"""
    return dict(_PATCHED_OPS)


def tensor_patched_ops() -> dict:
    """★F18b：返回走「算子型不真算实现」的 op 名（供观测「哪些被换成假值」）。"""
    return dict(_TENSOR_PATCHED)


def is_installed() -> bool:
    """是否已包装。"""
    return _installed