"""F20：给 ``torch_npu.npu_*`` 算子补**返回契约**（元组元数 + 真张量）。

## 现象（容器内亲验，2026-09-20）

权重加载完成后、`profile_run` 阶段（`determine_available_memory` 里的假前向）：

    vllm_ascend/models/deepseek_v4.py:991  hidden_states = self.input_layernorm(hidden_states)
      → vllm/model_executor/custom_op.py:136  return self._forward_method(*args, **kwargs)
        → vllm_ascend/ops/layernorm.py:82
            x, residual = torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
    ValueError: not enough values to unpack (expected 2, got 0)

## 根因（主代理亲验，容器内复现）

``MagicMock.__iter__`` 返回**空迭代器**（实测 ``iter(MagicMock()(1,2,3)) == []``）
⟹ **任何** ``a, b = torch_npu.npu_xxx(...)`` 解包都抛
``ValueError: not enough values to unpack (expected N, got 0)``。

`module_stub.py` 的 54 符号批量 stub 一律用 ``MagicMock``（对**属性链访问**
合适），但它**不满足"返回张量/元组"这一类契约**。真源码里
``= torch_npu.npu_*(...)`` 的解包点有 **200+ 处**（非 `_310p`），
其中 DSV4 前向必经的至少 8 个算子（见下表）。

★这是**契约类**缺陷（对齐 C15「算子返回契约」），不是单个算子的问题 —— 故
本模块**按契约种类**实现，而非逐算子写死。

## 契约来源（真源码静态推导，非猜测）

| 算子 | 返回 | 契约依据（file:line） |
|---|---|---|
| ``npu_rms_norm`` | ``(x, residual)`` | ``ops/layernorm.py:82``；``attention/sfa_v1.py:2019`` |
| ``npu_add_rms_norm`` | ``(x, _, residual)`` / ``(x, residual)`` | ``ops/layernorm.py:77,106``（★**两种**元数，取兼容元数 3） |
| ``npu_rotary_mul`` | Tensor（单值） | ``ops/rope_dsv4.py:284``（``y.copy_(x.view(...))`` ⟹ 必须是真张量） |
| ``npu_dynamic_quant`` | ``(quant, scale)`` | ``attention/dsa_v1.py:1880``、``fused_moe/moe_mlp.py:331`` |
| ``npu_dynamic_mx_quant`` | ``(quant, scale)`` | ``dsa_v1.py:1565``、``fused_moe/prepare_finalize.py:370`` |
| ``npu_quant_matmul`` | Tensor | ``dsa_v1.py:1881``、``fused_moe/moe_mlp.py:747`` |
| ``npu_grouped_matmul`` | Tensor | ``fused_moe/moe_mlp.py:187,232`` |
| ``npu_swiglu`` | Tensor | ``moe_mlp.py:248``、``ops/activation.py:41`` |
| ``npu_moe_token_unpermute`` | Tensor（单值） | ``fused_moe/token_dispatcher.py:429``（★F22 首撞点：返回值被喂给 ``vllm::maybe_pad_and_reduce``，MagicMock 被 torch 拒收） |
| ``npu_moe_token_permute`` | ``(Tensor, Tensor)`` | ``token_dispatcher.py:575,682``（双解包） |
| ``npu_moe_init_routing_v2`` | ``(Tensor, Tensor, Tensor, Tensor)`` | ``token_dispatcher.py:661``（**4 元**，第 3 个被 ``_`` 丢弃） |
| ``npu_moe_gating_top_k`` | ``(Tensor, Tensor, Tensor)`` | ``device/device_op.py:1251`` |

★**形状推导原则**（对齐 memory ``mock_910b_test_upper_layer_not_lower``）：
- **能静态推的**（rms_norm / rotary_mul / swiglu / quant_matmul 的主张量）：沿入参
- **推不出的**（quant 的 scale / add_rms_norm 的 residual）：给**极小占位张量**
  （数值不关心，只保"是真张量 + 可被后续算子消费"）
- **绝不给 MagicMock**：后续代码会对返回值做 ``.copy_`` / ``.view`` / ``.T`` /
  ``torch.matmul`` ⟹ MagicMock 会在**更远处**爆（更难定位）

## 与 F16（`npu_format_cast`）的关系

F16 修的是「返回值被赋给 ``.data``」；本模块修的是「返回值被**解包**或
**当张量用**」——同一类（返回契约）的两种表现形态。

## 合规性

- **不改 vllm/vllm-ascend 真源码一行**（本模块只装 ``torch_npu`` 模块属性）
- **无 ``if is_mock`` 分支**（装的是同一函数对象的 mock 实现，
  真 torch_npu 在场时本模块**不生效**；见 :func:`install` 的守卫）
- 数值不参与判据（CLAUDE.md：算子精度不验），只保 shape/dtype/元数契约
"""

from __future__ import annotations

import sys
from typing import Any, Callable

_installed = False

# 已装的真实现（供测试观测）——{attr_name: 函数}
_CONTRACTS: dict[str, Callable] = {}

# ★★运行期几何寄存器（F25 收官，2026-09-20）
#
# ## 为什么需要
#
# ``npu_moe_token_unpermute`` 的**输出 hidden 维无法从其入参推出**：
# 真链路上（``token_dispatcher.py:415-435`` ``token_combine``）调用形态为::
#
#     DeviceOperator.npu_moe_token_unpermute(
#         permuted_tokens=hidden_states,          # ★mock 下被降成 1 维 (128,)
#         sorted_indices=combine_metadata.expanded_row_idx,   # (1536,)
#         probs=combine_metadata.topk_weights,    # (256, 6)  ← 6 = top_k，非 hidden
#     )
#     final_hidden_states.view(combine_metadata.restore_shape)  # ← restore_shape 只在**调用方**
#
# ⟹ ``probs`` 只给出 (rows=256, top_k=6)，``permuted_tokens`` 在 mock 下形状不可靠，
# ``restore_shape`` 又不在入参里 ⟹ **hidden 维无解**。
#
# ## 解法（从真调用链自然得到，非猜测）
#
# MoE **dispatch 侧**（``npu_moe_token_permute`` / ``npu_moe_init_routing_v2``）
# 的入参就带着 ``(num_tokens, hidden)`` 的**真 hidden** ⟹ 在那里记下来，
# ``unpermute`` 时读回。同一层内 dispatch→combine 的 hidden 恒定（DSV4 = 4096）。
#
# ★这是"mock 记住真链路传过的结构参数"，与"读假 config 的 hidden_size"同源
# （结构参数全真值，v2 写满方案），但**更强**：它跟随真代码实际传参，
# 换模型/改配置自动跟随（对齐 memory ``mock_910b_qemu_generic_test_env``）。
_GEOM: dict[str, int] = {}   # {"hidden": int}


def _record_hidden_dim(d: int) -> None:
    """登记一个 hidden 候选维（只增不减，语义同 :func:`_record_hidden`）。"""
    if isinstance(d, int) and d > _GEOM.get("hidden", 0):
        _GEOM["hidden"] = d


def _record_hidden(t) -> None:
    """记录运行期 hidden 维（**只增不减**，见 ``_GEOM`` 长注释）。

    ★为什么只增不减（容器内实测 F32）：dispatch 侧算子（``_moe_token_permute`` /
    ``_moe_init_routing_v2``）在 **MoE 内部**也会被以**中间张量**调用
    （如 swiglu 后的 ``(tokens, moe_intermediate_size=2048)``）⟹
    无条件覆盖会把 hidden 写成 2048，而后 ``unpermute`` 输出 ``(256, 2048)``
    ⟹ 与 shared 侧 ``(256, 4096)`` 相加时广播失败
    （``moe_runner.py:674`` ``shared_output + fused_output``）。

    ★判据：MoE 各投影围绕真 hidden 展开，**hidden 是链路上最大的那个特征维**
    （4096 > 2048 > 128）⟹ 取历史最大值即真 hidden。
    """
    import torch

    if isinstance(t, torch.Tensor) and t.dim() >= 2:
        d = int(t.shape[-1])
        if d > _GEOM.get("hidden", 0):
            _GEOM["hidden"] = d


def install() -> None:
    """给 ``torch_npu`` 的契约类算子装真实现（幂等）。

    前置：``module_stub.install()`` 已跑（``sys.modules["torch_npu"]`` 在场）。
    ★真 ``torch_npu`` 在场（容器挂真卡）时**不生效**——守卫见下。
    """
    global _installed
    if _installed:
        return

    mod = sys.modules.get("torch_npu")
    if mod is None:
        _installed = True
        return

    # ★守卫（非 is_mock 判定）：只有当 ``npu_rms_norm`` 是**批量 stub**（MagicMock）
    #   时才替换。真 torch_npu 的该属性是 C 扩展函数 ⟹ 不是 MagicMock ⟹ 不碰。
    #   这保证真机环境（挂真 910B）行为逐字不变。
    try:
        from unittest.mock import MagicMock
    except Exception:  # noqa: BLE001
        _installed = True
        return

    current = getattr(mod, "npu_rms_norm", None)
    if current is None or not isinstance(current, MagicMock):
        _installed = True
        return

    from mock_torch_npu.kernel_hostcheck_contracts import register_fake_npu_ops, validate_npu_op_inputs

    def _wrap_with_hostcheck(op_name: str, orig_fn: Callable) -> Callable:
        def _checked(*args, **kwargs):
            import os as _os
            if _os.environ.get("MOCK_KERNEL_HOSTCHECK", "0") == "1":
                validate_npu_op_inputs(op_name, *args, **kwargs)
            return orig_fn(*args, **kwargs)
        _checked.__name__ = getattr(orig_fn, "__name__", op_name)
        return _checked

    for attr, fn in _build_contracts().items():
        wrapped = _wrap_with_hostcheck(attr, fn)
        setattr(mod, attr, wrapped)
        _CONTRACTS[attr] = wrapped

    register_fake_npu_ops()
    _installed = True


def _build_contracts() -> dict[str, Callable]:
    """构造契约实现表（lazy import torch：本函数只在 torch 就绪后被调）。"""
    return {
        "npu_rms_norm": _rms_norm,
        "npu_add_rms_norm": _add_rms_norm,
        "npu_rotary_mul": _rotary_mul,
        "npu_dynamic_quant": _dynamic_quant,
        "npu_dynamic_mx_quant": _dynamic_mx_quant,
        "npu_dynamic_block_quant": _dynamic_quant,
        # ★F25：matmul 族单列（输出最后一维 = weight.shape[0]，非激活维）
        "npu_quant_matmul": _matmul_out,
        "npu_grouped_matmul": _grouped_matmul_out,
        "npu_swiglu": _single_out,
        "npu_fast_gelu": _single_out,
        "npu_grouped_matmul_swiglu_quant_v2": _quant_pair,
        "npu_kronecker_quant": _quant_pair,
        # ★F22（2026-09-20 容器内实测暴露）：MoE 族 —— unpermute 的返回值被
        #   `vllm::maybe_pad_and_reduce`（C++ 算子）当 `x` 参数收 ⟹ MagicMock
        #   被 torch 拒收：`Expected a value of type 'Tensor' for argument 'x'
        #   but instead found type 'MagicMock'`。必须返回真张量。
        "npu_moe_token_unpermute": _moe_token_unpermute,
        "npu_moe_token_permute": _moe_token_permute,
        "npu_moe_init_routing_v2": _moe_init_routing_v2,
        "npu_moe_gating_top_k": _moe_gating_top_k,
        # ★F38（2026-09-21 容器内实测暴露）：atb 预热算子。
        #   `worker/worker.py:802` `_warm_up_atb()` 直接
        #   `torch_npu._npu_matmul_add_fp32(x, weight, c)` —— **下划线私有名**，
        #   不在 54 符号清单里 ⟹ 裸属性访问 `AttributeError`（MagicMock 兜底
        #   救不了：真源码取的是顶层属性，不是 `torch_npu.npu.*`）。
        #   真机语义 = 原地 `c += x @ weight` 的 atb op；**预热目的仅是触发
        #   算子加载**（`_310p/worker_310p.py:126` 甚至直接跳过），数值不关心。
        "_npu_matmul_add_fp32": _matmul_add_fp32,
        # ★F43（2026-09-21 容器内实测暴露）：MLA/DSA 的 **V 上投影**批矩阵乘。
        #   调用点（3 处）：`attention/mla_v1.py:902` `_v_up_proj`、
        #   `attention/dsa_v1.py:1622/1651`、`attention/sfa_v1.py:1363`。
        #   ★返回值**被当张量用**（`.reshape(-1, n_heads*v_head_dim)`）
        #   ⟹ MagicMock 会让 reshape 静默变 MagicMock，一路传到
        #   `torch.ops.vllm.matmul_and_reduce` 才报
        #   ``Expected a value of type 'Tensor' for argument 'input_parallel'
        #   but instead found type 'MagicMock'``（栈里 `Value:` 直指
        #   ``npu_transpose_batchmatmul().reshape()``）⟹ 必须给真张量。
        "npu_transpose_batchmatmul": _transpose_batchmatmul,
        # ★50-47（外部压测工具接入，2026-10-21）：随机采样（temperature>0）路径。
        #   `vllm bench serve` 默认不设 temperature ⟹ 服务端默认 1.0 ⟹
        #   `AscendTopKTopPSampler.forward_native` 非 greedy 分支调
        #   `torch_npu.npu_top_k_top_p`（vllm_ascend/sample/sampler.py:296/291）；
        #   此前全量 e2e 均 temp=0（greedy argmax）从不经过该算子 ⟹ MagicMock stub
        #   直达 `torch.empty_like(softmax(MagicMock))` 崩（EngineDeadError ⟹ 全 500）。
        #   ⟹ 补真实现（同 shape 的零张量，数值不关心）让外部压测任意温度可压 mock。
        "npu_top_k_top_p": _top_k_top_p,
    }


# ============================================================
# 实现（全部返回真张量；数值不关心，只保契约）
# ============================================================

def _first_tensor(args: tuple, kwargs: dict) -> Any:
    """取第一个张量入参（用于派生输出形状）。"""
    import torch

    for a in args:
        if isinstance(a, torch.Tensor):
            return a
    for v in kwargs.values():
        if isinstance(v, torch.Tensor):
            return v
    return None


def _mark_sem(buf: Any) -> Any:
    """给 mock 输出打「NPU 语义」标记（data_ptr/storage_ptr 入守卫集合）。

    ★#512 根因修复：守卫的短路判据是「任意入参与 NPU 语义（storage 在
    ``_MOCK_NPU_STORAGES``）」——此前 mock op 的所有 zeros/ones 输出都**不带**
    此标记，导致 GLM 中间激活（rms_norm 输出、MoE 的 mm 输入…）在消费它们的
    裸 ``torch.mm``/``add`` 等守卫算子处全部判定 miss ⟹ 真 CPU GEMM
    （稳态 decode 一次 forward 里 75 次 mm ≈ 153ms，占 79%）。
    mock 数值不关心（CLAUDE.md），打标后这些「NPU 语义输入」的裸算子被守卫
    短路成 zeros 同形张量，shape/dtype 不变、数值恒 0，符合 mock 宗旨。
    惰性 import guard 防循环依赖（两者同进程共享同一集合）。
    """
    try:
        import torch as _torch
        if hasattr(_torch, "compiler") and _torch.compiler.is_compiling():
            return buf
        from .std_op_npu_guard import mark_npu_semantic
        mark_npu_semantic(buf)
    except Exception:  # noqa: BLE001 - 标记失败不影响数值正确性
        pass
    return buf


def _zeros_like(t) -> Any:
    """同 shape/dtype/device 的零张量（无真张量时退化为 1 元素）。"""
    import torch

    if t is None:
        return _mark_sem(torch.zeros(1))
    return _mark_sem(torch.zeros_like(t))


def _empty_scalar_tensor() -> Any:
    """极小占位张量（量化 scale 族）。

    ★为什么给 ``(1,)`` 而非 ``(numel,)``：真 per-token scale 是
    ``(num_tokens,)``，但 mock **不保证数值/精度**（CLAUDE.md），
    且上层对 scale 通常只做 shape 传递/广播。★关键是**必须是真张量**，
    否则后续 ``.view`` / ``torch.matmul`` 会在更远处爆。

    ★dtype 恒 ``float32``（**不是**默认 dtype）：真机 per-token scale
    就是 fp32（``moe_mlp.py:184-185`` 甚至显式 ``.to(torch.float32)``）。
    """
    import torch

    return _mark_sem(torch.ones(1, dtype=torch.float32))


def _declared_dtype(kwargs: dict, *candidates) -> Any:
    """★F35 收官（容器内实测 2026-09-21）：**优先用调用方显式声明的输出 dtype**。

    ## 为什么必须认 ``output_dtype``（而非"跟激活"）

    容器内实测（``/tmp/f37_tp2.log``）::

        [DIAG-GMM] x=(1536,2048)/int8  w=(128,2048,4096)/int8  out_dtype_kw=torch.bfloat16

    真机链路上 gmm 的**激活与权重都是 int8**（w8a8 量化），但调用方
    **显式传入** ``output_dtype=torch.bfloat16``（真值来源
    ``moe_mlp.py:149`` ``_output_dtype = w2_scale[0].dtype`` ← w2 scale 是
    ``params_dtype`` = 模型 dtype = bf16；经 ``device_op.py:279-289``
    以 ``output_dtype=fallback_output_dtype`` 落到算子）。

    ⟹ **int8 激活只是"中间态"，输出该是 bf16**。
    旧的"跟激活 dtype"（F34 那一刀）在这里会把 int8 **原样透传**到 MoE 出口，
    再撞 ``npu_hc_post`` 的形状/dtype 校验
    （``torch_binding.cpp:1418`` ``x should be FLOAT16, BFLOAT16, or FLOAT32``）。

    ★判据优先级（从强到弱）：
    1. **``output_dtype`` kwarg**（调用方显式声明，最权威，真机就是这么传的）
    2. 激活张量的 dtype（无声明时的真机默认）
    3. ``None`` ⟹ 调用方回退

    Args:
        kwargs: 算子的关键字实参（找 ``output_dtype`` / ``dst_type``）。
        *candidates: 候选张量，按序取第一个真张量的 dtype。

    Returns:
        声明值 > 首个候选张量 dtype > ``None``。
    """
    import torch

    for key in ("output_dtype", "dst_type"):
        dt = kwargs.get(key)
        if isinstance(dt, torch.dtype):
            return dt
    return _out_dtype(*candidates)


def _out_dtype(*candidates) -> Any:
    """推导"跟激活张量一致"的输出 dtype（★F34 修法，容器内实测 2026-09-21）。

    ## 为什么必须有（F34 根因）

    旧实现里 MoE 链路上多处是**裸 ``torch.zeros(n_rows, hid)``**（无 dtype 参数）
    ⟹ 取 ``torch.get_default_dtype()`` = **float32**。而真机这条链路是
    **输入什么 dtype 就输出什么 dtype**（DSV4 = bfloat16）。后果（容器内实测）::

        deepseek_v4.py:999  hidden_states = self.hc_post(hidden_states, residual, post, comb)
        → csrc/torch_binding.cpp:1420  TORCH_CHECK(residual.dtype() == x.dtype(), ...)
        RuntimeError: x's dtype should be equal to residual's dtype.

    即：``self.mlp(hidden_states)``（MoE）交回 **fp32**，而
    ``residual = hidden_states.clone()``（``deepseek_v4.py:995``）取的是
    上一次 ``npu_hc_post`` 的输出 —— 其 dtype 由真 C++
    ``construct_hc_post_output_tensor``（``torch_binding.cpp:1385``）
    定为 **residual 的 dtype**（首轮 residual 来自输入嵌入 = bf16）⟹ 恒 bf16。
    两侧一 fp32 一 bf16 ⟹ 真 host-check 立刻拒绝。

    ## 判据（对齐真机语义，非"猜"）

    - ``npu_grouped_matmul`` / ``npu_quant_matmul``：真机 ``output_dtype``
      由**权重 scale 的 dtype**给出（``moe_mlp.py:149``
      ``_output_dtype = w2_scale[0].dtype``）⟹ 激活 dtype 即真输出 dtype。
    - ``npu_swiglu`` / ``npu_fast_gelu``：逐元素激活 ⟹ 与入参同 dtype。
    - ``npu_moe_token_unpermute``：纯重排（无算术）⟹ 与 ``permuted_tokens``
      同 dtype；``permuted_tokens`` 不可用时退到 ``probs``。

    ★与 CLAUDE.md 的关系：本项目**不验算子数值/精度**，但 **dtype 属"契约类"**
    （对齐 C15「算子返回值契约」= Device/Dtype/Shape 三情况）⟹ 必须成立。
    这不是"模拟大量计算"，只是让返回张量**贴真机的 dtype 契约**。

    Args:
        *candidates: 候选张量，按序取第一个**真张量**的 dtype。

    Returns:
        首个候选张量的 dtype；全无则 ``None``（调用方回退默认 dtype）。
    """
    import torch

    for t in candidates:
        if isinstance(t, torch.Tensor):
            return t.dtype
    return None


def _zeros(shape, dtype=None, like=None, kwargs=None) -> Any:
    """造零张量（F34/F35 统一入口）。

    dtype 判据优先级（经 :func:`_declared_dtype`）：
    1. ``kwargs["output_dtype"]`` / ``kwargs["dst_type"]``（调用方显式声明）
    2. ``like``（激活张量）的 dtype
    3. 显式 ``dtype`` 形参
    4. 退出到 torch 默认（仅"无任何线索"的死路）

    ★所有 MoE/MLP 出口都必须走本函数，禁止裸 ``torch.zeros(...)``
    （否则 dtype 静默变 fp32，见 :func:`_out_dtype` 的 F34 说明；
     且会丢掉调用方显式声明的 output_dtype，见 :func:`_declared_dtype` 的 F35 说明）。
    """
    import torch

    dt = _declared_dtype(kwargs or {}, like)
    if dt is None:
        dt = dtype
    if dt is None:
        if isinstance(shape, tuple):
            return _mark_sem(torch.zeros(*shape))
        return _mark_sem(torch.zeros(shape))
    if isinstance(shape, tuple):
        return _mark_sem(torch.zeros(*shape, dtype=dt))
    return _mark_sem(torch.zeros(shape, dtype=dt))


def _rms_norm(x, weight=None, epsilon=None, **kwargs):
    """``npu_rms_norm(x, gamma, epsilon) -> (Tensor, Tensor)``。

    ★真契约（``layernorm.py:82``）：**第 2 个返回值是 residual**，
    但调用点立刻用它做 ``if self.bias_loaded: x.add_(self.bias)`` —— 所以
    **必须是真张量**（否则 ``add_`` 在 MagicMock 上 AttributeError）。
    真实现里这是"归一化后的残差"（与输入同形）。
    """
    t = _first_tensor((x, weight), {})
    return _zeros_like(t), _zeros_like(t)


def _add_rms_norm(x, residual=None, weight=None, epsilon=None, **kwargs):
    """``npu_add_rms_norm(x, residual, gamma, eps) -> (Tensor, Tensor, Tensor)``。

    ★真契约（``layernorm.py:77``）：``x, _, residual = ...``（**3 元**）。
    ⚠️ 同一个算子在 ``vllm_ascend/_310p/ops/layernorm.py:16`` 也作 3 元解包，
    但 ``_310p`` 路径在 910B（``is_310p()==False``）下**不参与**（亲验
    ``platform.py:663`` / ``meta_registration.py:91`` 均以 ``is_310p()`` 门控）。
    ⟹ 取 3 元契约。
    """
    t = _first_tensor((x, residual), {})
    return _zeros_like(t), _zeros_like(t), _zeros_like(t)


def _rotary_mul(x, cos=None, sin=None, **kwargs):
    """``npu_rotary_mul(x, cos, sin, rotary_mode=...) -> Tensor``。

    ★真契约（``rope_dsv4.py:284-286``）：返回值立刻 ``x.view(ori_shape)``
    再被 ``y.copy_(...)`` ⟹ **必须是真张量且可 view**。
    """
    return _zeros_like(_first_tensor((x,), {}))


def _dynamic_quant(x, **kwargs):
    """``npu_dynamic_quant(x, dst_type=...) -> (quant, scale)``。

    ★真契约（``dsa_v1.py:1880`` / ``moe_mlp.py:331``）：2 元解包，
    第 1 个（量化后的激活）会被喂给 ``npu_quant_matmul`` ⟹ **必须真张量**。
    mock 不做真量化 ⟹ 第 1 元沿入参 shape（dtype 不强改，避免上层 dtype 断言）。
    """
    t = _first_tensor((x,), {})
    return _zeros_like(t), _empty_scalar_tensor()


def _dynamic_mx_quant(x, **kwargs):
    """``npu_dynamic_mx_quant(x, dst_type=...) -> (quant, scale)``。

    ★真契约（``dsa_v1.py:1565`` / ``prepare_finalize.py:370``）：同
    ``npu_dynamic_quant``，2 元。
    """
    return _dynamic_quant(x, **kwargs)


def _quant_pair(x, **kwargs):
    """``(Tensor, Tensor)`` 族（``npu_grouped_matmul_swiglu_quant_v2`` 等）。

    ★真契约（``device_op.py:1339`` ``out, out_scale = ...``）。
    """
    t = _first_tensor((x,), {})
    return _zeros_like(t), _empty_scalar_tensor()


def _moe_token_unpermute(
    permuted_tokens=None,
    sorted_indices=None,
    probs=None,
    restore_shape=None,
    **kwargs,
):
    """``npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs, restore_shape=) -> Tensor``。

    ★真契约（``token_dispatcher.py:426-432`` / ``:693`` / ``:702-708``）：
    ``DeviceOperator`` 包装层用**关键字**传参；★两条调用形态：
    - ``:706`` 显式传 ``restore_shape=``（``torch.Size``）⟹ 输出形状即它
    - ``:693`` ``npu_moe_token_unpermute(hidden_states, rev_global)`` ——
      **只有 2 个位置参数、无 ``restore_shape``**

    ★★F23/F24 根因（容器内实测，2026-09-20；见 ``/tmp/f24_trace.log``）：
    真链路上**真实实参**为
    ``permuted_tokens=()  sorted_indices=(1536,)  probs=(256, 6)``
    —— 即 ``permuted_tokens`` 是 **0 维**（上游 ``:556``
    ``hidden_states.untyped_storage().resize_(0)`` 释放了存储 ⟹ shape 不可用）。
    旧实现沿第一个张量入参派生 ⟹ 得 ``(1, 1)`` ⟹ 下游
    ``reduce_scatter`` 的 ``shape[0] % world_size == 0`` 断言失败
    （``base_device_communicator.py:234``，256 才整除 2）。

    ★**权威形状判据（按真语义静态推导）**：``unpermute`` 的输出行数
    = **原始 token 数**。真语义（``lora/fused_moe.py:91-97`` 权威描述）
    ``sorted_indices`` 按「原始 flat (token, k) 位置」索引 ⟹
    ``len(sorted_indices) == num_tokens × top_k``，而 ``probs`` 的形状就是
    ``(num_tokens, top_k)`` ⟹ **``probs.shape[0]`` 直接就是原始 token 数**。
    故取值优先级：``restore_shape`` > ``probs.shape[0]`` >
    ``sorted_indices`` 反推 > 保守 ``(1, 1)``。
    """
    import torch

    # 1) 真契约里最权威：调用方显式给的 restore_shape
    #    ★F34：dtype **不是** get_default_dtype()（= fp32），而是跟激活
    #    （permuted_tokens / probs）一致；真机 unpermute 是纯重排，不改 dtype。
    if restore_shape is not None:
        try:
            return _zeros(tuple(restore_shape), like=_first_tensor((permuted_tokens, probs, sorted_indices), kwargs), kwargs=kwargs)
        except Exception:  # noqa: BLE001 - 非法 shape ⟹ 退回启发式
            pass

    # 2) probs 的第 0 维 = 原始 token 数（真语义：probs 形状 (num_tokens, top_k)）
    n_rows = None
    if isinstance(probs, torch.Tensor) and probs.dim() >= 1:
        n_rows = int(probs.shape[0])
    # 3) 退一步：由 sorted_indices 反推（len = num_tokens × top_k）
    if n_rows is None and isinstance(sorted_indices, torch.Tensor):
        si = sorted_indices
        if si.dim() >= 2:
            n_rows = int(si.shape[0])
        elif si.numel() > 0:
            # 1 维时无法反推 top_k ⟹ 用 permuted_tokens 的 token 数兜底
            t = _first_tensor((permuted_tokens,), kwargs)
            if t is not None and t.dim() >= 1 and t.shape[0] > 0:
                n_rows = int(t.shape[0])

    # 4) ★hidden 维：入参**推不出**（见 `_GEOM` 的长注释）⟹ 读 dispatch 侧
    #    记下的运行期几何（真链路传过的 hidden）；再退到 permuted_tokens 的
    #    **二维**末维（1 维时末维是 token 数、不可用，故须 dim>=2）。
    hid = _GEOM.get("hidden")
    if hid is None and isinstance(permuted_tokens, torch.Tensor) and permuted_tokens.dim() >= 2:
        hid = int(permuted_tokens.shape[-1])

    # ★F34：dtype 跟激活（纯重排不改 dtype）
    _like = _first_tensor((permuted_tokens, probs, sorted_indices), kwargs)
    if n_rows is None or hid is None:
        return _zeros((n_rows or 1, hid or 1), like=_like, kwargs=kwargs)
    return _zeros((n_rows, hid), like=_like, kwargs=kwargs)


def _at_least_2d(t):
    """把 ``t`` 撑到至少 2 维（``(1,)`` / ``()`` ⟹ ``(1, 1)``）。

    ★为什么必须：DSV4 MoE 出口链（``prepare_finalize.py:527``）会对该结果调
    ``reduce_scatter(x, dim=0)``，其断言为 ``-x.dim() <= 0 < x.dim()`` ⟹
    **0 维张量必炸**（F23 实测）。撑维度不影响数值判据（mock 不验数值），
    但让"形状维度数"这一契约与真机（必 ≥2 维的 hidden states）一致。
    """
    import torch

    if t is None:
        return torch.zeros(1, 1)
    if t.dim() == 0:
        return t.reshape(1, 1)
    if t.dim() == 1:
        return t.reshape(1, -1)
    return t


def _moe_token_permute(tokens=None, indices=None, num_out_tokens=None, **kwargs):
    """``npu_moe_token_permute(tokens, indices, num_out_tokens=...) -> (Tensor, Tensor)``。

    ★真契约（``token_dispatcher.py:575``）：
    ``permutated_local_input_tokens, reversed_local_input_permutation_mapping = ...``
    —— **2 元**；第 2 元（反向置换映射）后续被当**索引张量**用 ⟹ 也须真张量。

    ★同时**记录运行期 hidden 维**（``tokens`` 的第 -1 维）供 ``unpermute`` 用
    （见 ``_GEOM`` 长注释）：本算子处于 MoE dispatch 侧，入参 ``tokens`` 的
    最后一维就是真 hidden。
    """
    t = _first_tensor((tokens, indices), kwargs)
    _record_hidden(t)
    return _zeros_like(t), _zeros_like(indices)


def _moe_init_routing_v2(x=None, *args, **kwargs):
    """``npu_moe_init_routing_v2(...) -> (Tensor, Tensor, Tensor, Tensor)``。

    ★真契约（``token_dispatcher.py:661``）：
    ``global_input_tokens, reversed_global_input_permutation_mapping, _, routed_scale = ...``
    —— **4 元**（第 3 被 ``_`` 丢弃）。

    ★同 :func:`_moe_token_permute`：dispatch 侧 ⟹ 记录运行期 hidden 维。
    """
    t = _first_tensor((x,), kwargs)
    _record_hidden(t)
    return _zeros_like(t), _zeros_like(t), _zeros_like(t), _empty_scalar_tensor()


def _moe_gating_top_k(x=None, *args, **kwargs):
    """``npu_moe_gating_top_k(x, k=..., ...) -> (Tensor, Tensor, Tensor)``。

    ★真契约（``device/device_op.py:1251``）：
    ``topk_weights, topk_ids, out = ...`` —— **3 元**；
    ``topk_ids`` 后续被当**整数索引**用（``index_fill`` / ``permute``）⟹
    须真张量（★这里给 ``int64``，比按入参 dtype 更贴真契约：
    真 gating 的 topk_ids 必为整数索引）。
    """
    import torch

    t = _first_tensor((x,), kwargs)
    n = 1 if t is None else int(t.shape[0])
    k = int(kwargs.get("k", 1) or 1)
    # ★F34/F35：第 1/3 元跟输入 dtype（真机 routing 权重与 logits 同 dtype）；
    #   第 2 元（topk_ids）**必须 int64**（真契约：整数索引，见 docstring）。
    return (
        _zeros((n, k), like=t, kwargs=kwargs),
        torch.zeros(n, k, dtype=torch.int64),
        _zeros((n, k), like=t, kwargs=kwargs),
    )


def _matmul_add_fp32(x=None, weight=None, c=None, *args, **kwargs):
    """``_npu_matmul_add_fp32(x, weight, c)`` —— atb 预热的原地矩阵乘加（★F38）。

    ★真机语义：``c += x @ weight``（**原地写 c**，返回 None 或 c）。
    ★调用现场（``worker/worker.py:795-802``）::

        x      = torch.rand((2, 4), dtype=torch.float16)
        weight = torch.rand((2, 4), dtype=torch.float16)
        c      = torch.rand((4, 4), dtype=torch.float32)
        torch_npu._npu_matmul_add_fp32(x, weight, c)   # 返回值被丢弃

    ★本 mock 实现策略：**原地零填充 c，返回 c**。

    - **为什么不动 x/weight**：真 op 的语义是"把结果累加进 c"，即
      x/weight 是输入、c 是 in-out；mock 只保证 `c` 仍是**同 shape/dtype
      的真张量**（后续无人读它的值——返回值当场丢弃）。
    - **为什么不真算 `x @ weight`**：数值主人不关心（CLAUDE.md），且真机
      这里的 shape 组合（`(2,4) @ (2,4)`）在标准 matmul 语义下本就不合法
      ⟹ 硬算反而会引入 shape 假设。**预热的目的只是触发算子加载**。
    - **反证**：若本函数缺失 ⟹ `AttributeError: module 'torch_npu' has no
      attribute '_npu_matmul_add_fp32'`，engine core 初始化直接失败
      （容器内实测 ``/tmp/f46_tp2.log``）。
    """
    import torch

    if isinstance(c, torch.Tensor):
        c.zero_()
        return c
    t = _first_tensor((x, weight), kwargs)
    return _zeros_like(t)


def _transpose_batchmatmul(x=None, y=None, *args, **kwargs):
    """``npu_transpose_batchmatmul(x, y, perm_x1=, perm_x2=, perm_y=)``（★F43）。

    ★真机语义：批维矩阵乘 + **结果维序置换** ——
    ``out = permute(bmm(permute(x, perm_x1), permute(y, perm_x2)), perm_y)``。

    ★调用现场（3 处，形状意图由源码注释与实参共同确定）::

        mla_v1.py:902   x: (N, B, L)  y=W_UV: (N, L, V)  perm_y=(1,0,2)
                        # 注释明写 "Multiply (N,B,L) x (N,L,V) -> (B,N,V)"
        dsa_v1.py:1622  x: (T, G, H)  y=wo_a.weight  perm_x1=(1,0,2) perm_y=(1,0,2)
        sfa_v1.py:1363  x, y  perm_x1=(1,0,2) perm_y=(1,0,2)

    ★**不硬编码任何具体形状**（通用逼真度，对齐 memory `qemu_generic_test_env`）——
    本实现按**真算子语义通式**推：把 x/y 按 ``perm_*`` 改成标准批矩阵乘布局，
    取结果维序，再按 ``perm_y`` 置换回去。

    ★实现选择：**只推形状、不真算数值**（数值主人不关心，CLAUDE.md）。
    故只需：
    1. 把 x 按 ``perm_x1``、y 按 ``perm_x2`` 视作 ``[..., M, K]`` / ``[..., K, N]``；
    2. 结果维序 = ``[...batch, M, N]``；
    3. 按 ``perm_y`` 置换最后几维（真算子只置换成 3 维 ⟹ 取最后 3 维）。
    """
    import torch

    tx = x if isinstance(x, torch.Tensor) else _first_tensor((x,), kwargs)
    ty = y if isinstance(y, torch.Tensor) else _first_tensor((y,), kwargs)
    if tx is None or ty is None:
        return _zeros((1, 1), like=tx or ty)

    def _perm(t, p):
        if t is None or not p or len(p) != t.dim():
            return tuple(t.shape) if t is not None else None
        return tuple(int(t.shape[i]) for i in p)

    shp_x = _perm(tx, kwargs.get("perm_x1"))
    shp_y = _perm(ty, kwargs.get("perm_x2"))
    if shp_x is None or shp_y is None:
        return _zeros(tuple(tx.shape), like=tx)

    # 批矩阵乘：x:[..., M, K] × y:[..., K, N] -> [..., M, N]
    m = shp_x[-2]
    n = shp_y[-1]
    batch = shp_x[:-2]

    out_shape = list(batch) + [m, n]
    out_shape = list(_perm_like(out_shape, kwargs.get("perm_y"), len(out_shape)))
    # ★输出 dtype 跟 x（真机 bmm 保激活 dtype；F34/F35 同源）
    return _zeros(tuple(out_shape), like=tx, kwargs=kwargs)


def _perm_like(shape, perm, ndim):
    """按 ``perm`` 置换 ``shape`` 的最后 ``ndim`` 维（``perm`` 长度不足则原样）。

    ★真算子的 ``perm_y`` 各调用点都是**长度 3**（如 ``(1, 0, 2)``），
    而结果可能是 3 维及以上（含 batch）⟹ 把 perm 作用在**末尾 3 维**上
    （对齐 `mla_v1.py:902` 注释 "-> (B,N,V)" 的 3 维语义）。
    """
    if not perm or len(perm) > ndim:
        return shape
    head = shape[: ndim - len(perm)]
    tail = shape[ndim - len(perm):]
    return head + [tail[i] for i in perm]


def _top_k_top_p(logits=None, *args, **kwargs):
    """``npu_top_k_top_p(logits, k=k, p=p) -> (Tensor)``。

    ★随机采样（temperature>0）路径（50-47 外部压测暴露，2026-10-21）：
    ``vllm_ascend/sample/sampler.py:296/291`` 的 top-k/top-p 过滤后 logits，
    shape 与入参一致。**只认位置参数 ``logits``**——k/p 也可能以 Tensor
    传入，不能当 shape 依据。
    """
    return _zeros_like(_first_tensor((logits,), {}))


def _single_out(x=None, *args, **kwargs):
    """``-> Tensor`` 族（逐元素激活，如 ``npu_swiglu`` / ``npu_fast_gelu``）：
    沿**第一个**张量入参派生（逐元素 ⟹ shape 与首个入参一致）。

    ⚠️ **matmul 族不得走本函数**（见 :func:`_matmul_out`）——它们的输出
    最后一维由**权重**决定，与激活入参不同。★F25（容器内实测）：
    ``shared_out = npu_quant_matmul(quantized_x, weight, ...)`` 若沿
    ``quantized_x`` 派生得 ``(256, 2048)``，与 routed 侧 ``(256, 4096)``
    相加时广播失败 ``The size of tensor a (2048) must match the size of
    tensor b (6) at non-singleton dimension 1``（moe_runner.py:674）。
    """
    for a in (x,) + args:
        if a is not None:
            import torch

            if isinstance(a, torch.Tensor):
                return _zeros_like(a)
    kw_t = _first_tensor((), kwargs)
    return _zeros_like(kw_t)


def _matmul_out(x=None, *args, **kwargs):
    """matmul 族：``out = x @ weight^T`` ⟹ ``(x.shape[0], weight.shape[0])``。

    ★真契约（``fused_moe_0_23_0.py:580/612`` 的 ``npu_quant_matmul``）：
    输出 = ``(num_tokens, out_features)``，其中 ``weight`` 是
    ``[out_features, in_features]`` ⟹ **输出最后一维 = ``weight.shape[0]``**。

    ★为什么要精确（而非"沿第一个入参"敷衍）：DSV4 MoE 出口会把
    routed 输出与 shared 输出**相加**（``moe_runner.py:674``
    ``result = shared_output + fused_output``）⟹ 两者最后一维必须相等
    （都 = ``hidden_size``）。敷衍取 x 的形状会让两侧不等而广播报错（F25）。

    Args:
        x: 激活张量（第 0 维 = token 数）。
        *args: 其余位置参数（第 1 个张量通常是 weight）。
        **kwargs: ``weight`` / ``weight_scale`` 等关键字。

    Returns:
        形状 ``(x.shape[0] or 1, out_features)`` 的真张量（数值为 0）。
    """
    import torch

    # 找 activation（第一个张量）与 weight（第二个张量）
    tensors = [a for a in (x,) + args if isinstance(a, torch.Tensor)]
    for v in kwargs.values():
        if isinstance(v, torch.Tensor):
            tensors.append(v)

    n_rows = int(tensors[0].shape[0]) if tensors and tensors[0].dim() >= 1 else 1
    k = int(tensors[0].shape[-1]) if tensors and tensors[0].dim() >= 1 else None

    # ★F32：把 matmul 的**输出维**也作为 hidden 候选登记（取历史最大值）。
    #   为什么：DSV4 的 attention/MoE 投影输出维都是 hidden（4096）⟹
    #   在 ``unpermute``/``gmm`` 需要未知 hidden 兜底时，这里是最早的真来源。
    if out_dim_probe := (int(tensors[1].shape[0]) if len(tensors) > 1 and tensors[1].dim() == 2 else None):
        _record_hidden_dim(out_dim_probe)
    if k is not None:
        _record_hidden_dim(k)

    # ★weight 维数 > 2 时（分片/分块排布），下面的 d0/d1 判据不适用 ⟹
    #   用运行期真 hidden（``_GEOM``）兜底。
    #   ⚠️ **不要把它写成"NZ 分形格式"**：假 ``torch.npu.npu_format_cast``
    #   （``npu_namespace.py:110``）是**直通**（不真做 NZ 变换）⟹ mock 下
    #   weight 恒为 ND；DSV4 实测 ``npu_quant_matmul`` 的 shared-expert 权重
    #   是标准 2D，本分支不触发。详见 :func:`_grouped_matmul_out` 的 F25 说明。
    _act = tensors[0] if tensors else None
    for _t in tensors[1:]:
        if _t.dim() > 2:
            _h = _GEOM.get("hidden")
            if _h is not None:
                # ★F34：输出 dtype 跟激活（真机 output_dtype 来自 weight scale）
                return _zeros((n_rows, _h), like=_act, kwargs=kwargs)

    # ★weight 的**排布方向不确定**（★F25 实测，容器内真几何）：
    #   - `qkv_proj`  : a=[(128,4096),(4096,4096)] ⟹ 两维相同，看不出方向
    #   - `down_proj` : a=[(128,2048),(2048,4096)] ⟹ 真输出 (128,4096)
    #     ⟹ weight 是 **[in_features, out_features]（Ascend/NF 排布）**，
    #       与 PyTorch 的 [out, in] **相反**。
    #   ⚠️ 不能一律取 `shape[0]`（会在 down_proj 上给 2048 ⟹ 与 routed 侧
    #   4096 相加时广播失败，即 F25 现象）。
    # ★通用判据：**weight 中与激活最后一维（k）不等的那一维就是 out_features**
    #   （matmul 的收缩维必须等于 k）。两维都等于 k（方阵）时取 shape[0]
    #   （无歧义，且真机上此时 0/1 维等价）。
    out_dim = None
    for t in tensors[1:]:
        if t.dim() < 2:
            continue
        d0, d1 = int(t.shape[0]), int(t.shape[1])
        if k is not None and d0 == k and d1 != k:
            out_dim = d1          # [in, out] 排布
        elif k is not None and d1 == k and d0 != k:
            out_dim = d0          # [out, in] 排布
        else:
            out_dim = d0          # 方阵或无法判定 ⟹ 取第 0 维
        break
    if out_dim is None:
        out_dim = k if k is not None else 1

    # ★F35：优先认调用方声明的 output_dtype（w8a8 下激活 int8 但输出要 bf16）；
    #   ★F34：无声明时退到激活 dtype（真机 output_dtype 由权重 scale 的 dtype 给出）。
    return _zeros((n_rows, out_dim), like=tensors[0] if tensors else None, kwargs=kwargs)


def _unwrap_list(v):
    """若 ``v`` 是 list/tuple，取其中第一个张量（★真契约：gmm 用列表传参）。

    ★F25 实测真调用形态（``moe_mlp.py:231/252``）::

        hidden_states = torch_npu.npu_grouped_matmul(
            x=[unquantized_hidden_states],   # list
            weight=[w1],                     # list
            antiquant_scale=[w1_scale],      # list
            ...
        )[0]                                 # ← 返回是 list，取 [0]

    ⟹ 契约实现必须**看穿 list**，否则 ``_first_tensor`` 找不到张量、
    退化成 ``torch.zeros(1, 1)`` ⟹ 上游 geometry 被污染（F25 现象链）。
    """
    import torch

    if isinstance(v, (list, tuple)):
        for e in v:
            if isinstance(e, torch.Tensor):
                return e
        return None
    return v if isinstance(v, torch.Tensor) else None


def _grouped_matmul_out(x=None, *args, **kwargs):
    """grouped matmul 族：★**入参是 list、返回也是 list**（真契约见 :func:`_unwrap_list`）。

    ★为什么返回 list 而非张量：调用点一律 ``(...)[0]``（``moe_mlp.py:195/242/261``）
    ⟹ 返张量会让 ``[0]`` 取到**张量第 0 行**（静默错误几何！），必须返 list。

    ★★输出维判据（F25 收官，容器内实测 2026-09-20）——gmm1 与 gmm2 必须**分开推**:

    真链路上 gmm 的 weight 是**转置过的 ND 张量**，形状 **``[E, K, N]``**
    （``fused_moe.py:115-119`` ``.transpose(1, 2).contiguous()``）：

    | 调用点 | weight 形状 | 语义 | 输出维 N |
    |---|---|---|---|
    | gmm1 ``moe_mlp.py:187`` | ``[E, hidden, 2·inter]`` | ``W_gate_up^T`` | ``2·inter`` = 4096 |
    | gmm2 ``device_op.py:279`` | ``[E, inter, hidden]`` | ``W_down^T`` | ``hidden`` = 4096 |

    两者 N **恰好都等于 4096**（DSV4：``hidden`` = ``2·moe_intermediate_size``），
    但**上游是不同来源** ⟹ 不能用一个全局 ``_GEOM`` 常量糊过去（换模型即错）。
    正确判据 = **weight 的最后一维**（``N`` 恒在末位）。

    ★为什么**必须**这么精确：MoE 出口把 routed 与 shared 输出**相加**
    （``moe_runner.py:674`` ``shared_output + fused_output``）⟹
    gmm2 若按 ``x.shape[-1]``（= inter = 2048）出，就与 shared 侧 4096 广播失败。
    ★为什么不能沿用"与 K 不等的那一维"（``_matmul_out`` 的判据）：
    gmm1 的 K(=hidden=4096) 与 N(=2·inter=4096) **相等** ⟹ 判据退化取 ``shape[0]``
    = ``E`` = 128 ⟹ 错（这正是 trace 里 ``-> [(1536, 2048)]`` 的成因：
    128 传给了下一级 swiglu，再被 inter 覆盖）。
    """
    import torch

    xs = _unwrap_list(x)
    ws = _unwrap_list(args[0]) if args else _unwrap_list(kwargs.get("weight"))
    if xs is None:
        return [torch.zeros(1, 1)]
    n_rows = int(xs.shape[0]) if xs.dim() >= 1 else 1
    k = int(xs.shape[-1]) if xs.dim() >= 1 else None

    # ★判据：weight 末维 = out_features（转置后排布 ``[E, K, N]``）。
    out_dim = None
    if ws is not None and ws.dim() >= 2:
        out_dim = int(ws.shape[-1])
    # 退路①：末维与 K 相同（方阵投影）时仍成立，无需特判；此处只需防"末维推不出"。
    # 退路②：weight 缺失/退化 ⟹ 用 dispatch 侧记下的运行期真 hidden 兜底。
    if out_dim is None:
        out_dim = _GEOM.get("hidden")
    if out_dim is None:
        out_dim = k if k is not None else 1
    # ★F35：**认调用方声明的 output_dtype**（真机 w8a8 下激活/权重都是 int8，
    #   但 output_dtype=bf16 ⟹ 输出必须 bf16，不能透传 int8）。
    #   ★F34：无声明时退到激活 dtype（裸 zeros 会让 self.mlp 交回 fp32）。
    return [_zeros((n_rows, out_dim), like=xs, kwargs=kwargs)]


# ============================================================
# 观测（供测试/审计）
# ============================================================

def is_installed() -> bool:
    """是否已装契约实现。"""
    return _installed


def contracts() -> dict[str, Callable]:
    """已装的 ``{attr_name: 实现}``（供测试断言契约面）。"""
    return dict(_CONTRACTS)


def contract_arity() -> dict[str, int]:
    """各契约算子的**返回元数**（供测试锁死，防回归成 MagicMock）。"""
    import torch

    probe = torch.zeros(2, 4)
    out: dict[str, int] = {}
    for name, fn in _CONTRACTS.items():
        try:
            r = fn(probe, probe)
        except TypeError:
            try:
                r = fn(probe)
            except Exception:  # noqa: BLE001
                continue
        except Exception:  # noqa: BLE001
            continue
        out[name] = len(r) if isinstance(r, tuple) else 1
    return out