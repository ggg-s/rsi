"""DSV4-shaped group descriptors (deployment parameters, not findings).

The audit executor is model-agnostic; this example supplies the group
geometry the deployment actually uses so a caller can assemble a faithful
fixture without re-deriving the spec constructors.

DSV4 (DeepSeek-V4-Flash) has compress_ratio groups 4 and 128 plus
sliding-window groups (window=128), block_size=32, head_size=512+index.
"""

from __future__ import annotations


def groups(ratios=(4, 128), n_swa_layers=1, window=128, head_size=576,
           block_size=32):
    import torch
    from vllm_ascend.core.kv_cache_interface import (
        AscendMLAAttentionSpec, AscendSlidingWindowMLASpec)

    out = []
    for i, ratio in enumerate(ratios):
        out.append({
            f"l{i}.attn": AscendMLAAttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=head_size,
                dtype=torch.bfloat16, cache_dtype_str="bfloat16",
                model_version="deepseek_v4", compress_ratio=ratio,
                scale_dim=0, scale_dtype=torch.float16),
        })
    for j in range(n_swa_layers):
        out.append({
            f"s{j}.attn": AscendSlidingWindowMLASpec(
                block_size=block_size, num_kv_heads=1, head_size=head_size,
                dtype=torch.bfloat16, cache_dtype_str="bfloat16",
                sliding_window=window, alignment=None,
                model_version="deepseek_v4"),
        })
    return out
