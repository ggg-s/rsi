"""B1/B2/C1 的符号清单真源（显式列举，便于审计）。

来源（主代理从 vllm-ascend 源码扫描归档）：
- ``TORCH_NPU_SYMBOLS``: ``lib/_decompile/_vllm_ascend_used_torch_npu_ops.txt``（54 项）
- ``TORCH_NPU_ATTR_SYMBOLS``: ``torch.npu.*`` 属性面（B2）
- ``C_ASCEND_OPS``: **三源并集**（75 项，见下）

★命名约定（关键，2026-09-18 主代理全量核实）：
``TORCH_NPU_SYMBOLS`` 里的名字是**剥离 ``npu_`` 前缀**的形式（如 ``"add_rms_norm"``），
但源码真实调用是 ``torch_npu.npu_add_rms_norm(...)``（``layernorm.py:77`` 等）。
**54/54 符号在源码中均以 ``torch_npu.npu_<name>`` 出现，裸名 0 个** →
装模块属性时必须补回 ``npu_`` 前缀（见 :func:`torch_npu_attr_name`）。

★``C_ASCEND_OPS`` 的**三源并集**口径（2026-09-18 修正，原 64 项漏源）：

============  =====  ==================================================
源            数量   说明
============  =====  ==================================================
归档          64     ``lib/_decompile/_vllm_ascend_used_C_ascend_ops.txt``
                     = vllm **Python 层实际调用**的 op ∪ Python dummy 注册
C++ 注册表    67     ``csrc/torch_binding.cpp`` 的 ``ops.def(...)``
                     ★口径：**67 = 唯一 op 名数**；``grep -c "ops.def("`` = **69** 次调用，
                     差 2 = ``chunk_gated_delta_rule_fwd_h`` / ``chunk_fwd_o``
                     各注册 2 次（310P 分支重复，即 doc34 §6.1 的"跨分支重复 2"）
Python 侧      8     ``vllm_ascend/ops/__init__.py::register_dummy_fusion_op()``
                     用 ``dummyFusionOp`` 类**直接赋值**到 ``torch.ops._C_ascend.<name>``
                     （CANN 融合算子占位，C++ 侧无注册）
============  =====  ==================================================

- 归档 ∩ C++ = 56；归档有 C++ 无 = 8（即 Python dummy 那批）；
  C++ 有归档无 = 11（Python 层未调用的 C++ op，**原 64 清单漏掉的就是这 11 个**）。
- **并集 = 75**；``C_ASCEND_OPS`` 取并集，保证 mock 下 ``torch.ops._C_ascend.*``
  **全部可解析**（"通用逼真度"要求，对齐 memory ``qemu_generic_test_env``）。

★那 11 个补入项的 host-check 归属（主代理逐个亲验 C++ 实现）：

============================  =========  ==================================
op                           归属       判据（file:line）
============================  =========  ==================================
``swap_blocks``              **可 mock** 纯转发 aclrt，无 host 校验
``indexer_compress_epilog``  **可 mock** 纯 ``EXEC_NPU_CMD`` 单行转发
``compressor_metadata_out``  host-check ``check_compressor_metadata_*`` 手写校验
``get_masked_input_and_mask`` host-check 59 行全手写 CPU 逻辑
``get_npu_storage_shape``    host-check 纯 host storage 描述读取
``moe_grouped_matmul``       host-check ``at::empty`` 按输入 shape 分配
``grouped_matmul_swiglu_quant`` host-check 链上含 a8w4 判据 + shape 推导
``npu_load_index_kv_cache``  host-check ``construct_*_output_tensor`` shape 推导
``npu_hc_pre``               host-check ``check_hc_pre_shape_and_dtype``
``npu_hc_pre_inv_rms``       host-check ``TORCH_CHECK`` + shape 推导
``npu_hc_pre_sinkhorn``      host-check ``construct_*_output_tensor`` + InferShape
============================  =========  ==================================

→ 故 ``C_ASCEND_OPS`` 75 项中，**交集 30 项禁 mock，实际 mock 数 = 45**。
"""

from __future__ import annotations

# --- B1: torch_npu 顶层属性（54 项，清单裸名形式，装属性时补 npu_ 前缀）---
TORCH_NPU_SYMBOLS: tuple[str, ...] = (
    "add_rms_norm",
    "apply_rotary_pos_emb",
    "attention_update",
    "convert_weight_to_int4pack",
    "dynamic_block_quant",
    "dynamic_mx_quant",
    "dynamic_quant",
    "fast_gelu",
    "format_cast",
    "fused_infer_attention_score",
    "fused_infer_attention_score_v2",
    "fusion_attention",
    "gather_pa_kv_cache",
    "grouped_matmul",
    "grouped_matmul_swiglu_quant",
    "grouped_matmul_swiglu_quant_v2",
    "interleave_rope",
    "kronecker_quant",
    "kv_quant_sparse_flash_attention",
    "kv_rmsnorm_rope_cache",
    "lightning_indexer",
    "matmul_compress_dequant",
    "mla_prolog_v2",
    "mla_prolog_v3",
    "mm_all_reduce_base",
    "mm_reduce_scatter_base",
    "moe_distribute_combine",
    "moe_distribute_combine_v2",
    "moe_distribute_dispatch",
    "moe_distribute_dispatch_v2",
    "moe_finalize_routing",
    "moe_gating_top_k",
    "moe_gating_top_k_softmax",
    "moe_init_routing_v2",
    "moe_token_permute",
    "moe_token_unpermute",
    "mrope",
    "prefetch",
    "prompt_flash_attention",
    "quant_grouped_matmul_dequant",
    "quantize",
    "quant_lightning_indexer",
    "quant_matmul",
    "recurrent_gated_delta_rule",
    "rms_norm",
    "rotary_mul",
    "scatter_nd_update_",
    "scatter_pa_kv_cache",
    "sign_bits_unpack",
    "swiglu",
    "top_k_top_p",
    "transpose_batchmatmul",
    "transpose_quant_batchmatmul",
    "weight_quant_batchmatmul",
)

# --- B2: torch.npu.* 属性（33 项；含必须返 int 220 的 get_soc_version）---
TORCH_NPU_ATTR_SYMBOLS: tuple[str, ...] = (
    "current_stream",
    "stream",
    "synchronize",
    "get_soc_version",
    "set_compile_mode",
    "lightning_indexer",
    "npu_format_cast",
    "device_count",
    "set_device",
    "current_device",
    "Event",
    "Stream",
    "is_available",
    "is_initialized",
    "memory_allocated",
    "max_memory_allocated",
    "memory_reserved",
    "max_memory_reserved",
    "empty_cache",
    "get_device_properties",
    "get_device_name",
    "set_stream",
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "get_amp_supported_dtype",
    "get_device_capability",
    "can_device_access_peer",
    "device_count_per_node",
    "set_per_process_memory_fraction",
    "mem_get_info",
    "init",
    "manual_seed_all",
    "exchange_device",
)

# --- C1: Python 侧实际调用的 _C_ascend op（64 项，清单原样含 npu_ 前缀）---
C_ASCEND_OPS: tuple[str, ...] = (
    "batch_matmul_transpose",
    "bgmv_expand",
    "bgmv_shrink",
    "chunk_fwd_o",
    "chunk_gated_delta_rule_fwd_h",
    "compressor",
    "compressor_metadata",
    "device_print",
    "device_print_tensor",
    "dispatch_ffn_combine",
    "dispatch_gmm_combine_decode",
    "dynamic_per_token_scaled_fp8_quant",
    "dynamic_scaled_fp8_quant",
    "fused_add_rms_norm",
    "fused_add_rms_norm_static_fp8_quant",
    "grouped_matmul_swiglu_quant_v2",
    "grouped_matmul_swiglu_quant_weight_nz",
    "grouped_matmul_swiglu_quant_weight_nz_tensor_list",
    "indexer_compress_epilog_v2",
    "inplace_partial_rotary_mul",
    "kv_compress_epilog",
    "matmul_allreduce_add_rmsnorm",
    "mla_preprocess",
    "moe_gating_top_k",
    "moe_gating_top_k_hash",
    "npu_add_rms_norm_bias",
    "npu_causal_conv1d_310",
    "npu_causal_conv1d_custom",
    "npu_copy_and_expand_eagle_inputs",
    "npu_dequant_swiglu_quant",
    "npu_fused_gdn_gating",
    "npu_gemma_rms_norm",
    "npu_hamming_dist_top_k",
    "npu_hc_post",
    "npu_hc_pre_v2",
    "npu_kv_quant_sparse_attn_sharedkv",
    "npu_kv_quant_sparse_attn_sharedkv_metadata",
    "npu_kv_quant_sparse_flash_attention",
    "npu_lightning_indexer",
    "npu_lightning_indexer_quant",
    "npu_moe_init_routing_custom",
    "npu_ngram_spec_decode",
    "npu_recurrent_gated_delta_rule",
    "npu_recurrent_gated_delta_rule_310",
    "npu_reshape_and_cache_bnsd",
    "npu_rms_norm_dynamic_quant",
    "npu_scatter_nd_update_v2",
    "npu_sign_bits_pack",
    "npu_sparse_attn_sharedkv",
    "npu_sparse_attn_sharedkv_metadata",
    "npu_sparse_flash_attention",
    "npu_swiglu_group_quant",
    "npu_vllm_quant_lightning_indexer",
    "npu_vllm_quant_lightning_indexer_metadata",
    "rms_norm",
    "rms_norm_dynamic_per_token_quant",
    "rms_norm_static_fp8_quant",
    "sgmv_expand",
    "sgmv_shrink",
    "static_scaled_fp8_quant",
    "store_kv_block",
    "store_kv_block_metadata",
    "swap_blocks_batch",
    "transpose_kv_cache_by_block",
    # --- 以下 11 项由 C++ 注册表补入（2026-09-18；原 64 归档清单未含）---
    # 其中 swap_blocks / indexer_compress_epilog 可 mock，其余 9 项归 host-check（C4）
    "compressor_metadata_out",
    "get_masked_input_and_mask",
    "get_npu_storage_shape",
    "grouped_matmul_swiglu_quant",
    "indexer_compress_epilog",
    "moe_grouped_matmul",
    "npu_hc_pre",
    "npu_hc_pre_inv_rms",
    "npu_hc_pre_sinkhorn",
    "npu_load_index_kv_cache",
    "swap_blocks",
)


def torch_npu_attr_name(symbol: str) -> str:
    """把清单裸名映射为源码真实调用名（补 ``npu_`` 前缀）。

    Args:
        symbol: 清单里的名字（如 ``"add_rms_norm"``）。

    Returns:
        源码中真实使用的属性名（如 ``"npu_add_rms_norm"``）。
    """
    return symbol if symbol.startswith("npu_") else f"npu_{symbol}"


def torch_npu_attr_names() -> tuple[str, ...]:
    """返回 54 个符号的**真实调用名**（均带 ``npu_`` 前缀）。"""
    return tuple(torch_npu_attr_name(s) for s in TORCH_NPU_SYMBOLS)