"""C3：``transpose_kv_cache_by_block`` 拦截（DSV4 专项）。

★关键事实（主代理亲验，**修正 doc 50-03 §C3 的原判断**）：

``transpose_kv_cache_by_block`` 的 Python 调用点**带 ``enable_custom_op()`` 守卫**：

- ``mooncake_hybrid_connector.py:855`` — ``if use_fused_op and enable_custom_op():``
- ``mooncake_connector.py:1240`` — 同族守卫

而 ``enable_custom_op()``（``vllm_ascend/utils.py:409``）内部 **``import vllm_ascend.vllm_ascend_C``**；
mock 环境不加载真 ``vllm_ascend_C.so`` → ImportError → ``_CUSTOM_OP_ENABLED = False``。

**推论**：mock 下该调用点**根本不触发**，走的是 ``else: self.reformat_kv_cache(...)``
纯 PyTorch 分支（``:863``）。

因此 C3 的定位从「必须承接的拦截」变为 **「op 仍须注册（防守卫被绕过 / 增量代码改判据），
但语义路径以注册兜底为主」**：

1. **注册**（本模块 ``install()``）：让 ``torch.ops._C_ascend.transpose_kv_cache_by_block``
   在 mock 下**可解析**——这是「通用逼真度」要求（mock 不预知增量代码，
   若主人后续代码去掉守卫直接调，不能 AttributeError 崩）。
2. **语义实现**：返回与 ``blockIDs`` 同 shape 的 zeros（数值不关心），
   并记 CV2 身份事件（阶段 5 校验器读）。
3. **触发条件校验**：仅记事件，不在本层判「是否在 KV transfer 末尾」——
   那需要阶段 5 的上下文校验器（CV3/H4）。

C++ 落点：``torch_binding.cpp:687-701``（P1 ``EXEC_NPU_CMD(aclnnTransposeKvCacheByBlock, ...)``，
**8 个入参**：``kCache[] / vCache[] / blockIDs / blockSize / headNum / headDim / splitNum / layerNum``）。
真 schema（``torch_binding.cpp:2509``）::

    transpose_kv_cache_by_block(Tensor[] kCache, Tensor[] vCache, Tensor blockIDs,
                                int blockSize, int headNum, int headDim,
                                int splitNum, int layerNum) -> ()
"""

from __future__ import annotations

from typing import Any

from . import p4_ops

_REGISTERED = False

# ★必须全局持有 Library 实例：局部变量在函数返回后被 GC，
#   `Library.__del__` 会撤销全部 define → 调用时报
#   "expected at most 1 argument(s) but received 8"（C1 用 `_LIB` 全局持有同理）。
_LIB: Any = None


def transpose_kv_cache_by_block_impl(
    k_cache: Any,
    v_cache: Any,
    block_ids: Any,
    block_size: int,
    head_num: int,
    head_dim: int,
    split_num: int,
    layer_num: int,
) -> None:
    """mock 实现：记账 + CV2 身份钩子；**返回 None**（真 op 返回 ``-> ()``）。

    ★注意返回值语义：真 schema 是 ``-> ()``（无返回值），
      原 doc 50-03 写的 ``return _zeros_like(block_ids)`` **与实际不符**。
      此处遵循真 schema，**不返回**任何张量；``block_ids`` 不被原地修改。
    """
    n_blocks = 0
    try:
        n_blocks = int(block_ids.numel())
    except Exception:
        try:
            n_blocks = len(block_ids)
        except TypeError:
            n_blocks = 0

    p4_ops.record({
        "op": "transpose_kv_cache_by_block",
        "n_blocks": n_blocks,
        "n_k_layers": _len_or_zero(k_cache),
        "n_v_layers": _len_or_zero(v_cache),
        "block_size": int(block_size),
        "head_num": int(head_num),
        "head_dim": int(head_dim),
        "split_num": int(split_num),
        "layer_num": int(layer_num),
    })
    # CV2（H3）：block 身份集合 ↔ 目标布局的一致性（阶段 5 填实）
    p4_ops.cv2_identity(block_ids, k_cache)
    return None


def _len_or_zero(x: Any) -> int:
    try:
        return len(x)
    except TypeError:
        return 0


def install() -> None:
    """注册 ``transpose_kv_cache_by_block`` 到 ``torch.ops._C_ascend``。

    幂等：重复调用只注册一次。``torch`` 不可用（未装）时静默跳过。
    """
    global _REGISTERED, _LIB
    if _REGISTERED:
        return
    try:
        import torch
    except ImportError:
        return

    # ★复用 C1（ops.py）已建的 Library 实例：同一 namespace 起两个 `Library` 对象
    #   会互相清空对方的 define（C1 的兜底 define 与 C3 的真 define 争夺同一 op 名）。
    from . import ops as _ops

    lib = _ops._get_lib()
    _LIB = lib  # 全局持有（防 GC）
    schema = (
        "transpose_kv_cache_by_block(Tensor[] kCache, Tensor[] vCache, "
        "Tensor blockIDs, int blockSize, int headNum, int headDim, "
        "int splitNum, int layerNum) -> ()"
    )
    try:
        lib.define(schema)
    except Exception:
        pass
    # ★阶段 3 / A2：双 key 注册（PrivateUse1 贴真 + CPU 让 mock 内可调）。
    #   真 key 取自 C++ 源码；mock 内张量是 CPU，不补 CPU 注册则真调用
    #   NotImplementedError（R1/R2）。同一实现函数对象，无 mock 分支。
    from . import npu_backend

    npu_backend.register_dual_key(
        lib, "transpose_kv_cache_by_block",
        transpose_kv_cache_by_block_impl, primary_key="PrivateUse1",
    )
    _REGISTERED = True


def is_registered() -> bool:
    return _REGISTERED


__all__ = [
    "install", "is_registered",
    "transpose_kv_cache_by_block_impl",
]