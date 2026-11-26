"""J3：假权重生成（v2「写满方案」）。

**核心原则**（doc 22 §4 v2 / doc 29 SR6+SR15 / CLAUDE.md 已定结论）：
- **权重名清单必须与真索引逐名一致**（``fake_model/quant_model_weights.safetensors.index.json``，103176 名）
  —— 名字决定 vllm ``load_weights`` 的**代码路径与执行次数**（SR15），必须全真。
- **shape 由真 config 推导**（结构参数全真值）—— 但体积用 ``torch.empty``（sparse/惰性）+ 假数值，
  不落 300GB 盘（数值不关心，task 3）。
- 5 项纯性能参数可精简（`max_model_len`→1024 等，见 CLAUDE.md）。

**为什么以名字为锚**：名字是确定的（真索引已给），shape 是推导的（可由 config 算）。
以"推导出的名字集合 == 真索引名字集合"作为**最强正确性判据**（J3 自测断言）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# 每层公共结构权重（23 个，★口径 A：shared_experts 归 expert 侧，不含在公共内）
COMMON_LAYER_STEMS: tuple[str, ...] = (
    # Attention（MLA，DSV4 由 head_dim 推导，无 kv_lora_rank 等字段）
    "attn.wq_a.weight", "attn.wq_a.weight_scale", "attn.wq_a.weight_offset",
    "attn.wq_b.weight", "attn.wq_b.weight_scale", "attn.wq_b.weight_offset",
    "attn.wkv.weight", "attn.wkv.weight_scale", "attn.wkv.weight_offset",
    "attn.wo_a.weight", "attn.wo_b.weight",
    "attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink",
    # mHC（hyper-connection）
    "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
    "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale",
    # Norm
    "attn_norm.weight", "ffn_norm.weight",
    # Gate（每层必有的 weight；变体 bias/tid2eid 另加）
    "ffn.gate.weight",
)
# -> len(COMMON_LAYER_STEMS) == 23

# Compress 层共有（attn.compressor.*，4 个；非 dense 层）
COMPRESSOR_STEMS: tuple[str, ...] = (
    "attn.compressor.ape", "attn.compressor.norm.weight",
    "attn.compressor.wgate.weight", "attn.compressor.wkv.weight",
)
# 仅 Compress-4 层（attn.indexer.*，8 个；★以真索引名字为准，
#   原稿猜的 `attn.indexer.wk.*` / `k_norm.weight` **真名不存在**）
INDEXER_STEMS: tuple[str, ...] = (
    "attn.indexer.weights_proj.weight",
    "attn.indexer.wq_b.weight", "attn.indexer.wq_b.weight_scale", "attn.indexer.wq_b.weight_offset",
    "attn.indexer.compressor.ape", "attn.indexer.compressor.norm.weight",
    "attn.indexer.compressor.wgate.weight", "attn.indexer.compressor.wkv.weight",
)

# 全局（非分层的顶层权重）
GLOBAL_STEMS: tuple[str, ...] = (
    "embed.weight",
    "norm.weight",
    "head.weight",
    "hc_head_base", "hc_head_fn", "hc_head_scale",
)

# MTP 层（1 层，相对名以 mtp.0. 为前缀）
# ★43 个非 expert（以真索引名字为准）；MTP 用 `ffn.gate.bias`（非 tid2eid）
MTP_EXTRA_STEMS: tuple[str, ...] = (
    "attn.attn_sink", "attn.kv_norm.weight", "attn.q_norm.weight",
    "attn.wkv.weight", "attn.wkv.weight_scale", "attn.wkv.weight_offset",
    "attn.wo_a.weight", "attn.wo_b.weight",
    "attn.wq_a.weight", "attn.wq_a.weight_scale", "attn.wq_a.weight_offset",
    "attn.wq_b.weight", "attn.wq_b.weight_scale", "attn.wq_b.weight_offset",
    "attn_norm.weight", "ffn_norm.weight",
    "e_proj.weight", "emb.tok_emb.weight", "enorm.weight",
    "h_proj.weight", "hnorm.weight", "head.weight", "norm.weight",
    "ffn.gate.weight", "ffn.gate.bias",
    "ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.weight_scale", "ffn.shared_experts.w1.weight_offset",
    "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.weight_scale", "ffn.shared_experts.w2.weight_offset",
    "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.weight_scale", "ffn.shared_experts.w3.weight_offset",
    "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
    "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale",
    "hc_head_base", "hc_head_fn", "hc_head_scale",
)


@dataclass
class WeightSpec:
    """一个权重的名字与（推导的）shape。"""

    name: str
    shape: tuple[int, ...] = field(default_factory=tuple)
    dtype: str = "bfloat16"


def load_real_names(index_path: Path) -> list[str]:
    """读真权重索引的**全部名字**（权威锚点，103176 个）。"""
    data = json.loads(Path(index_path).read_text())
    return sorted(data["weight_map"].keys())


def layer_kind(compress_ratio: int) -> str:
    """按 ``compress_ratios[i]`` 判层类型。

    Args:
        compress_ratio: ``config.compress_ratios[i]``。

    Returns:
        ``"dense"``（cr=0）/ ``"compress4"``（cr=4）/ ``"compressN"``（其余，如 128）。
    """
    if compress_ratio == 0:
        return "dense"
    if compress_ratio == 4:
        return "compress4"
    return "compressN"


def gate_stem(layer_idx: int, cfg: dict[str, Any]) -> str:
    """返回该层的 gate 变体名（★二选一，由 ``num_hash_layers`` 决定）。

    Args:
        layer_idx: 层号（0 起）。
        cfg: 真 config。

    Returns:
        ``"ffn.gate.tid2eid"``（层号 < num_hash_layers）或 ``"ffn.gate.bias"``。
    """
    return "ffn.gate.tid2eid" if layer_idx < cfg["num_hash_layers"] else "ffn.gate.bias"


def derive_layer_stems(layer_idx: int, cfg: dict[str, Any]) -> list[str]:
    """推导某层的**全部非 expert 相对名**（含 gate 变体、compressor、indexer）。"""
    lt = layer_kind(cfg["compress_ratios"][layer_idx])
    stems = list(COMMON_LAYER_STEMS)
    stems.append(gate_stem(layer_idx, cfg))
    if lt != "dense":
        stems.extend(COMPRESSOR_STEMS)
    if lt == "compress4":
        stems.extend(INDEXER_STEMS)
    return stems


def derive_all_names(cfg: dict[str, Any]) -> list[str]:
    """推导**全模型权重名集合**（用于与真索引比对）。

    ★循环上界用 ``num_hidden_layers``（43，层 0..42），**不是** ``len(compress_ratios)``（44）
    —— 第 44 项（索引 43）不属于主层（防 phantom ``layers.43.*``）。
    """
    names: list[str] = list(GLOBAL_STEMS)

    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["n_routed_experts"]
    for i in range(n_layers):                       # ★0..42
        stems = list(derive_layer_stems(i, cfg))
        # 共享专家（n_shared_experts=1）：★真索引里每个共享专家权重也带 `_scale`/`_offset`
        # （与 routed experts 同，W8A8）——共 3 投影 × 3 = 9 个/层
        for proj in ("w1", "w2", "w3"):
            base = f"ffn.shared_experts.{proj}"
            stems += [f"{base}.weight", f"{base}.weight_scale", f"{base}.weight_offset"]
        names.extend(f"layers.{i}.{s}" for s in stems)
        # routed experts：★W8A8 每投影 3 名（weight + _scale + _offset）
        for e in range(n_experts):
            for proj in ("w1", "w2", "w3"):
                base = f"layers.{i}.ffn.experts.{e}.{proj}"
                names += [f"{base}.weight", f"{base}.weight_scale", f"{base}.weight_offset"]

    names.extend(f"mtp.0.{s}" for s in MTP_EXTRA_STEMS)
    # ★MTP 的 routed experts（真索引：mtp.0.ffn.experts.{0..255}.{w1,w2,w3}.{weight,scale,offset}
    #   = 256×3×3 = 2304，与实测 2347 − 43 = 2304 吻合）
    for e in range(n_experts):
        for proj in ("w1", "w2", "w3"):
            base = f"mtp.0.ffn.experts.{e}.{proj}"
            names += [f"{base}.weight", f"{base}.weight_scale", f"{base}.weight_offset"]
    return names


def compare_with_real(cfg: dict[str, Any], real_names: list[str]) -> dict[str, Any]:
    """把推导名集合与真索引名集合比对（J3 正确性判据）。

    ⚠️ **实测提示**：真索引含 ``_scale``/``_offset`` 双后缀（W8A8）、且 ``experts``
    每投影 3 名，本简化推导需按真清单补齐；本函数用于**暴露差集**以便迭代收敛。

    Returns:
        ``{"real": n, "derived": n, "missing": [...], "extra": [...]}``
    """
    real_set = set(real_names)
    derived_set = set(derive_all_names(cfg))
    return {
        "real": len(real_set),
        "derived": len(derived_set),
        "missing": sorted(real_set - derived_set)[:20],
        "extra": sorted(derived_set - real_set)[:20],
        "missing_total": len(real_set - derived_set),
        "extra_total": len(derived_set - real_set),
    }


def build_fake_state_dict(cfg: dict[str, Any], *, dtype: str = "bfloat16",
                          seed: int = 0) -> Iterator[tuple[str, Any]]:
    """按**真名字清单**惰性生成假权重（数值假、shape 由 config 推导）。

    产出 ``(name, tensor)`` 生成器；tensor 用 ``torch.empty``（不落盘、内容无意义）。

    Args:
        cfg: 真 config。
        dtype: 张量 dtype（默认 bfloat16，对齐真 config）。
        seed: 随机种子（数值不关心，仅为可复现）。

    Yields:
        ``(weight_name, torch.Tensor)``。
    """
    import torch

    torch_dtype = getattr(torch, dtype)
    for spec in derive_all_specs(cfg):
        yield spec.name, torch.empty(spec.shape, dtype=torch_dtype)


def derive_all_specs(cfg: dict[str, Any]) -> list[WeightSpec]:
    """推导全部权重的 (name, shape)（shape 由真 config 结构参数算）。"""
    from .weight_shapes import shapes_for_config

    shapes = shapes_for_config(cfg)
    return [WeightSpec(name=n, shape=shapes.get(n, ())) for n in derive_all_names(cfg)]