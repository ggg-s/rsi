"""C4：手写 host 校验的 op 清单（方案 B 硬边界——**禁 mock**）。

★为什么禁 mock：这些 op 的实现是**与硬件无关的真实 host CPU 校验/推导**
（`CheckShape`/`CheckDtype`/`TORCH_CHECK`/`at::empty` 按输入 shape 分配），
属真实业务逻辑，必须原样跑真 `libcust_opapi.so`（CLAUDE.md 硬边界）。
只让 kernel/DMA 走假 `libascendcl.so`。

来源（三部分，2026-09-18 修正后）：

1. **doc 34 §6.1 P1 表 ✅ 19 个** — 手写 aclnn 层含真 host 校验
2. **doc 34 §6.1 P2 表 ✅ 4 个** — `bgmv_*` / `sgmv_*`（带 stream + host-check）
3. **C++ 注册表补入 9 个**（★2026-09-18 主代理逐 op 亲验 `torch_binding.cpp`；
   原 64 归档清单漏掉这批，导致 C4 曾漏列）：

   ==============================  ==========================================
   op                              判据（file:line）
   ==============================  ==========================================
   ``compressor_metadata_out``     ``check_compressor_metadata_common/outputs``
   ``get_masked_input_and_mask``   59 行全手写 CPU 逻辑（`at::empty_like`+`OpCommand`）
   ``get_npu_storage_shape``       ``NPUBridge::GetNpuStorageImplDesc`` 纯 host 读取
   ``grouped_matmul_swiglu_quant`` 链上 `_weight_nz` 含 a8w4 判据 + `at::empty({m,n/2})`
   ``moe_grouped_matmul``          `at::empty` 按 `weight_list[0].sizes()[2]` 分配
   ``npu_hc_pre``                  ``check_hc_pre_shape_and_dtype``（``:1574``）
   ``npu_hc_pre_inv_rms``          `TORCH_CHECK` ×3 + shape 推导（``:1602``）
   ``npu_hc_pre_sinkhorn``         `construct_hc_pre_sinkhorn_output_tensor` + InferShape
   ``npu_load_index_kv_cache``     `construct_load_index_kv_cache_output_tensor`（``:1991``）
   ==============================  ==========================================

   ★其中 ``npu_hc_pre`` / ``npu_hc_pre_inv_rms`` 原已在 P1 表内（属"本就该有"），
     ``npu_hc_pre_sinkhorn`` 是**新发现**（同族三兄弟的第三个，原表只列了 pre/pre_v2/inv_rms）。

合计 **19 + 4 + 9 = 32** 个（去重前）；去重后 **30 个**（见 :data:`HOSTCHECK_OPS`）。

★与 C1 的关系：C1 清单 75 项中，**30 项**是本表成员（含 `npu_` 前缀归一化）→
``ops.install_all()`` 必须**排除这 30 个**，实际 mock 数 = 75 − 30 = **45**。
"""

from __future__ import annotations

# doc 34 §6.1 P1 表中带 ✅ 的 19 个（手写 aclnn 层）
HOSTCHECK_P1_19: tuple[str, ...] = (
    "chunk_fwd_o",
    "compressor",
    "compressor_metadata",
    "inplace_partial_rotary_mul",
    "moe_gating_top_k",
    "moe_gating_top_k_hash",
    "npu_dequant_swiglu_quant",
    "npu_fused_gdn_gating",
    "npu_hc_pre",
    "npu_hc_pre_inv_rms",
    "npu_hc_pre_v2",
    "npu_kv_quant_sparse_flash_attention",
    "npu_lightning_indexer",
    "npu_lightning_indexer_quant",
    "npu_moe_init_routing_custom",
    "npu_recurrent_gated_delta_rule",
    "npu_rms_norm_dynamic_quant",
    "npu_sparse_flash_attention",
    "npu_vllm_quant_lightning_indexer",
)

# doc 34 §6.1 P2 表中带 ✅ 的 4 个（+stream +host-check）
HOSTCHECK_P2_4: tuple[str, ...] = (
    "bgmv_shrink",
    "bgmv_expand",
    "sgmv_shrink",
    "sgmv_expand",
)

# ★C++ 注册表补入的 9 个（2026-09-18；主代理逐 op 亲验）
HOSTCHECK_CPP_9: tuple[str, ...] = (
    "compressor_metadata_out",
    "get_masked_input_and_mask",
    "get_npu_storage_shape",
    "grouped_matmul_swiglu_quant",
    "moe_grouped_matmul",
    "npu_hc_pre_sinkhorn",
    "npu_load_index_kv_cache",
    # 下面 2 个原在 P1 表内，此处为口径完整性重复列出（去重后无影响）
    "npu_hc_pre",
    "npu_hc_pre_inv_rms",
)

HOSTCHECK_OPS_23: tuple[str, ...] = HOSTCHECK_P1_19 + HOSTCHECK_P2_4

# 去重后的完整清单（保持首次出现顺序）
HOSTCHECK_OPS: tuple[str, ...] = tuple(
    dict.fromkeys(HOSTCHECK_P1_19 + HOSTCHECK_P2_4 + HOSTCHECK_CPP_9)
)


def _strip_npu(name: str) -> str:
    """去掉 ``npu_`` 前缀（C1 清单里的名字可能带前缀，host-check 清单不带）。"""
    return name[4:] if name.startswith("npu_") else name


HOSTCHECK_STEMS: frozenset[str] = frozenset(_strip_npu(n) for n in HOSTCHECK_OPS)


def is_hostcheck_op(name: str) -> bool:
    """判断某 op 名是否为 host-check op（比对时忽略 ``npu_`` 前缀）。

    Args:
        name: C1/C4 清单里的 op 名（可带或不带 ``npu_`` 前缀）。

    Returns:
        True 表示该 op 含真 host 校验/推导，**禁 mock**。
    """
    return _strip_npu(name) in HOSTCHECK_STEMS


def hostcheck_count() -> int:
    """返回去重后的 host-check op 数。"""
    return len(HOSTCHECK_OPS)