"""J3 的 shape 推导（结构参数全真值，v2 写满方案）。

★shape 公式来源（真源码，非猜测）：
- ``vllm_src/vllm/models/deepseek_v4/attention.py:194-230``（MLA 投影）
- ``.../mla_attention.py:1305-1319``（DSV4 维度全由 ``head_dim`` 推导，
  **无** ``kv_lora_rank``/``qk_nope_head_dim``/``v_head_dim`` 字段）

取值范围（体积不落盘，仅供 ``torch.empty`` 建张量）——数值不关心（task 3）。

## ★shape 的"两侧"区别（2026-09-18 实装时查明，勿混淆）

| 视角 | experts 权重 | 说明 |
|---|---|---|
| **checkpoint 侧（本模块推导的）** | `w1.(2*I, H)` / `w2.(I, H)` / `w3.(H, I)`，**未合并、未分片** | 权重文件里的名字与 shape |
| **模型侧（`xpu/model.py:319-350`）** | `w13_weight.(n_local, 2*I, H//2)` uint8 / `w2_weight.(n_local, H, I//2)` uint8 | 已合并（w1+w3→w13）、已 TP 分片、已 4-bit 打包 |

本模块推导的是**checkpoint 侧** shape（用于造假权重文件 → 喂给 loader）。

⚠️ **体积核对不作验收判据**：checkpoint 侧元素数算得 ~490GB（int8 口径），而真
`metadata.total_size` = 300.0GB——差值来自模型侧的 **uint8 4-bit 打包 / TP 分片 / block 量化**
（见上表 `H//2`、`I//2`）。**SR15 只要求"名字/路径/执行次数"一致**，体积/数值不在判据内
（CLAUDE.md：存储用 MetaTensor/sparse 降到 ~100MB 级）。
"""

from __future__ import annotations

from typing import Any

# 真权重名 → shape 推导（部分依赖层类型/层号，见 shapes_for_config）


def shapes_for_config(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """推导某 config 下**全部权重**的 ``{name: shape}``。

    ★与 :func:`mock_torch_npu.weight_gen.derive_all_names` 产出的名字**一一对应**。

    Args:
        cfg: 真 config（含全部结构参数）。

    Returns:
        ``{weight_name: shape}``。
    """
    from .weight_gen import (
        COMMON_LAYER_STEMS,
        COMPRESSOR_STEMS,
        INDEXER_STEMS,
        MTP_EXTRA_STEMS,
        derive_layer_stems,
    )

    h = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    q_lora = cfg["q_lora_rank"]
    o_lora = cfg["o_lora_rank"]
    n_groups = cfg["o_groups"]
    vocab = cfg["vocab_size"]
    n_exp = cfg["n_routed_experts"]
    moe_int = cfg["moe_intermediate_size"]
    n_shared = cfg["n_shared_experts"]
    hc_mult = cfg["hc_mult"]
    idx_head_dim = cfg["index_head_dim"]
    idx_n_heads = cfg["index_n_heads"]
    n_layers = cfg["num_hidden_layers"]

    shapes: dict[str, tuple[int, ...]] = {}

    # --- 全局（非分层）---
    shapes["embed.weight"] = (vocab, h)
    shapes["norm.weight"] = (h,)
    shapes["head.weight"] = (vocab, h)
    # head 侧 mHC：与层内同公式（base=[mix_hc] / fn=[mix_hc, hc_dim] / scale=[hc_mult]）
    _mix_hc = (2 + hc_mult) * hc_mult
    _hc_dim = hc_mult * h
    shapes["hc_head_base"] = (_mix_hc,)
    shapes["hc_head_fn"] = (_mix_hc, _hc_dim)
    shapes["hc_head_scale"] = (1,)     # ★真源码 model.py:1023 `torch.empty(1)`（非 [3]）

    # --- 每层（含专家）---
    for i in range(n_layers):
        for stem in derive_layer_stems(i, cfg):
            shapes[f"layers.{i}.{stem}"] = _stem_shape(
                stem, h=h, n_heads=n_heads, head_dim=head_dim, q_lora=q_lora,
                o_lora=o_lora, n_groups=n_groups, hc_mult=hc_mult, moe_int=moe_int,
                idx_head_dim=idx_head_dim, idx_n_heads=idx_n_heads,
            )
        # 共享专家（n_shared_experts=1）
        # ★checkpoint 侧 shape（MoE MLP 常规）：
        #   w1: (I_shared, H)  — gate 投影，输入 H
        #   w3: (H, I_shared)  — up 投影，**输出 H、输入 I**（不是 (H,H)！）
        #   w2: (H, I_shared)  — down 投影
        #   I_shared = moe_intermediate_size * n_shared_experts
        for proj in ("w1", "w2", "w3"):
            base = f"layers.{i}.ffn.shared_experts.{proj}"
            i_s = moe_int * n_shared
            shapes[f"{base}.weight"] = (i_s, h) if proj == "w1" else (h, i_s)
            shapes[f"{base}.weight_scale"] = (1,)
            shapes[f"{base}.weight_offset"] = (1,)
        # routed experts（同公式，I = moe_intermediate_size）
        for e in range(n_exp):
            for proj in ("w1", "w2", "w3"):
                base = f"layers.{i}.ffn.experts.{e}.{proj}"
                shapes[f"{base}.weight"] = (moe_int, h) if proj == "w1" else (h, moe_int)
                shapes[f"{base}.weight_scale"] = (1,)
                shapes[f"{base}.weight_offset"] = (1,)

    # --- gate ---
    # 已含在 derive_layer_stems（gate.weight / gate.bias / gate.tid2eid）

    # --- MTP 层 ---
    for stem in MTP_EXTRA_STEMS:
        shapes[f"mtp.0.{stem}"] = _stem_shape(
            stem, h=h, n_heads=n_heads, head_dim=head_dim, q_lora=q_lora,
            o_lora=o_lora, n_groups=n_groups, hc_mult=hc_mult, moe_int=moe_int,
            idx_head_dim=idx_head_dim, idx_n_heads=idx_n_heads,
            vocab=vocab, hc_vocab=(vocab, h * hc_mult),
        )
    for e in range(n_exp):
        for proj in ("w1", "w2", "w3"):
            base = f"mtp.0.ffn.experts.{e}.{proj}"
            shapes[f"{base}.weight"] = (moe_int, h) if proj == "w1" else (h, moe_int)
            shapes[f"{base}.weight_scale"] = (1,)
            shapes[f"{base}.weight_offset"] = (1,)

    return shapes


def _stem_shape(stem: str, *, h: int, n_heads: int, head_dim: int, q_lora: int,
                o_lora: int, n_groups: int, hc_mult: int, idx_head_dim: int,
                idx_n_heads: int, moe_int: int = 2048, vocab: int | None = None,
                hc_vocab: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """单相对名 → shape（公式源：``attention.py:194-230`` + ``xpu/model.py:841-842``）。"""
    nhd = n_heads * head_dim
    mix_hc = (2 + hc_mult) * hc_mult     # ★(2+4)*4 = 24
    hc_dim = hc_mult * h                # ★4*4096 = 16384

    table: dict[str, tuple[int, ...]] = {
        # --- MLA（DSV4：wkv=q_lora? 不，wkv 出 head_dim）---
        "attn.wq_a.weight": (q_lora, h),
        "attn.wq_b.weight": (nhd, q_lora),
        "attn.wkv.weight": (head_dim, h),
        "attn.wo_a.weight": (n_groups * o_lora, nhd // n_groups),
        "attn.wo_b.weight": (h, n_groups * o_lora),
        "attn.q_norm.weight": (q_lora,),
        "attn.kv_norm.weight": (head_dim,),
        "attn.attn_sink": (n_heads,),
        # --- mHC（★真公式 model.py:841-842：mix_hc=(2+hc_mult)*hc_mult=(2+4)*4=24，
        #   hc_dim=hc_mult*hidden_size=4*4096=16384；与 memory 实测 [24]/[24,16384] 一致）---
        "hc_attn_base": (mix_hc,),
        "hc_attn_fn": (mix_hc, hc_dim),
        # ★memory 实测 hc_scale = [3]（不是 mix_hc=24）——查 model.py 是 3 路门控权重
        "hc_attn_scale": (3,),
        "hc_ffn_base": (mix_hc,),
        "hc_ffn_fn": (mix_hc, hc_dim),
        "hc_ffn_scale": (3,),
        # --- Norm ---
        "attn_norm.weight": (h,),
        "ffn_norm.weight": (h,),
        # --- Gate（行数 = n_routed_experts = 256）---
        "ffn.gate.weight": (256, h),
        "ffn.gate.bias": (256,),
        "ffn.gate.tid2eid": (256, h),
        # --- Compressor（非 dense 层）---
        "attn.compressor.ape": (head_dim,),
        "attn.compressor.norm.weight": (head_dim,),
        "attn.compressor.wgate.weight": (head_dim, h),
        "attn.compressor.wkv.weight": (head_dim, h),
        # --- Indexer（仅 compress4）---
        "attn.indexer.weights_proj.weight": (idx_n_heads, h),
        "attn.indexer.wq_b.weight": (idx_n_heads * idx_head_dim, q_lora),
        "attn.indexer.compressor.ape": (idx_head_dim,),
        "attn.indexer.compressor.norm.weight": (idx_head_dim,),
        "attn.indexer.compressor.wgate.weight": (idx_head_dim, h),
        "attn.indexer.compressor.wkv.weight": (idx_head_dim, h),
        # --- MTP 专属 ---
        "e_proj.weight": (h, h),
        "h_proj.weight": (h, h),
        "hnorm.weight": (h,),
        # MTP 共享专家（与主层同公式：I_s = moe_intermediate_size * n_shared_experts）
        "ffn.shared_experts.w1.weight": (moe_int * 1, h),
        "ffn.shared_experts.w2.weight": (h, moe_int * 1),
        "ffn.shared_experts.w3.weight": (h, moe_int * 1),
        "ffn.shared_experts.w1.weight_scale": (1,),
        "ffn.shared_experts.w2.weight_scale": (1,),
        "ffn.shared_experts.w3.weight_scale": (1,),
        "ffn.shared_experts.w1.weight_offset": (1,),
        "ffn.shared_experts.w2.weight_offset": (1,),
        "ffn.shared_experts.w3.weight_offset": (1,),
        "enorm.weight": (h,),
        "norm.weight": (h,),
        "head.weight": (vocab or 129280, h),
        "emb.tok_emb.weight": hc_vocab or (129280, h * hc_mult),
        "hc_head_base": (mix_hc,),
        "hc_head_fn": (mix_hc, hc_dim),
        "hc_head_scale": (1,),     # ★model.py:1023
    }
    # ★注意：mHC 的 `hc_*_scale` 是**结构权重**（[mix_hc]），不是量化 scale——必须先查表。
    # 量化 scale/offset（W8A8 per-tensor）一律 (1,)。
    if stem in table:
        return table[stem]
    if stem.endswith("_scale") or stem.endswith("_offset"):
        return (1,)
    return table.get(stem, ())