#!/usr/bin/env python3
"""J3 / E3：生成 DSV4 假权重（v2 写满方案）。

设计依据：`docs/40_fake_weights_generation.md`（§2 config / §3 权重清单 / §4 存储方案 / §8 验收判据）。

## 核心策略（★"最简单最靠谱优先"）

**shape 来源 = 真模型 `.safetensors` 的 header**，而非从 config 推导：
- `.safetensors` 文件头是**明文 JSON**（前 8 字节长度 + JSON），**只读前几 KB**
  即可拿到全部张量的 `shape` / `dtype` / 数据偏移，**不需要读 300GB 数据**。
- 真权重名来自 `quant_model_weights.safetensors.index.json`（103176 个真名）。
⟹ 生成的假权重与真模型**逐名逐 shape 一致**，零推导错误风险
（doc40 §3.2 用的是"从 config 推导"，本脚本改为"读真 header"，更可靠且更简单）。

## config 策略

**真 config 逐字复制，仅改 `max_position_embeddings` 一项**（doc40 §2 / E3-2）。

## 存储方案

- **`--mode sparse`（★默认推荐）**：写**真 shape 的全零 `.safetensors`**，但数据体用
  **文件打洞**（`seek` 到末尾写 1 字节）⟹ **语义与 `zeros` 完全等价**（读回就是全零），
  而**磁盘实际占用降到 KB 级**。
  实测：1024×4096 的 int8 张量，表观 4.2MB / 实际 **8KB**，
  `safetensors.safe_open` 读回 shape/dtype/sum 全部正确。
  ★这是 doc40 §4「sparse 优化降 ~100MB 级」的正解，
  **优于 `meta`**（meta 语义不同、依赖加载器兼容）也**优于 `zeros`**（300GB 会挤爆宿主盘）。
- `--mode zeros`（doc40 §4 方案 C）：写真张量，**磁盘 279.4 GiB**。
  ★**实测宿主根盘仅剩 288G** ⟹ 此模式在本环境**会写爆根盘**（影响生产），**不要用**。
- `--mode meta`（方案 A）：只写 shape 元数据（`torch.empty(device="meta")`）。
  **仅当加载器兼容 MetaTensor 时可用**；语义与真权重不同。

## 用法（在 199 mock 容器内跑）

    # ★推荐：稀疏全零（磁盘 KB 级，加载器读回全零）
    python3 scripts/gen_fake_weights.py \
        --real /mnt/sfs_turbo/DeepSeek-V4-Flash-w8a8-mtp \
        --out  /mock_910b/fake_weights/dsv4-w8a8 \
        --mode sparse

    # 只生成 config + 校验 name/shape（不写分片，用于快速自检）
    python3 scripts/gen_fake_weights.py --real <real> --out <out> --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

# 5 项可精简的**纯性能**参数（doc40 §1.1）——只在 CLI 用，不进 config.json
CLI_RELAXABLE = {
    "--max-model-len": ("1024", "真值 262144"),
    "--max-num-seqs": ("2", "真值 32"),
    "--max-num-batched-tokens": ("256", "真值 4096"),
    "--gpu-memory-utilization": ("0.5", "真值 0.95"),
}

# config.json 中**唯一允许改动**的字段（doc40 §2）
CONFIG_ONLY_CHANGE = "max_position_embeddings"
CONFIG_ONLY_CHANGE_VALUE = 1024  # 真值 1048576


# --------------------------------------------------------------------------
# safetensors header 只读解析（★不需要读数据体）
# --------------------------------------------------------------------------
def read_safetensors_header(path: Path) -> dict:
    """读 `.safetensors` 文件头 JSON（只读前 ~几 MB，不碰数据体）。

    safetensors 格式：前 8 字节 = header 长度（小端 u64），其后为该长度的 JSON，
    JSON 形如 `{"<tensor_name>": {"dtype": "BF16", "shape": [..], "data_offsets": [s,e]}, ...}`。

    Args:
        path: `.safetensors` 文件路径。

    Returns:
        解析后的 header dict（去掉 `__metadata__` 键）。

    Raises:
        ValueError: 文件头长度异常（>64MB，防误读大文件）。
    """
    with path.open("rb") as f:
        head_len = struct.unpack("<Q", f.read(8))[0]
        if head_len > 64 * 1024 * 1024:
            raise ValueError(f"{path.name}: header 长度异常 {head_len}")
        raw = f.read(head_len)
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return header


def collect_real_shapes(real_dir: Path) -> tuple[dict, dict]:
    """遍历真模型所有分片 header，收集 `name -> (shape, dtype)` 与 `name -> shard`。

    Returns:
        (shapes, shard_of)：shapes[name]=(shape_list, dtype_str)；shard_of[name]=文件名。
    """
    index_path = real_dir / "quant_model_weights.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"真权重索引不存在: {index_path}")
    weight_map = json.loads(index_path.read_text())["weight_map"]

    shapes: dict[str, tuple] = {}
    shard_of: dict[str, str] = {}
    shards = sorted({v for v in weight_map.values()})
    print(f"真模型: {len(weight_map)} 个张量 / {len(shards)} 个分片")

    for i, shard in enumerate(shards, 1):
        sp = real_dir / shard
        header = read_safetensors_header(sp)
        for name, meta in header.items():
            shapes[name] = (list(meta["shape"]), meta["dtype"])
            shard_of[name] = shard
        if i % 10 == 0 or i == len(shards):
            print(f"  已读 header {i}/{len(shards)}", flush=True)

    missing = set(weight_map) - set(shapes)
    if missing:
        print(f"WARN: index.json 有 {len(missing)} 个名不在 header 里（示例 {sorted(missing)[:3]}）")
    return shapes, shard_of


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
def gen_config(real_dir: Path, out_dir: Path) -> dict:
    """真 config 逐字复制，**仅改 `max_position_embeddings` 一项**（doc40 §2 / E3-2）。

    Returns:
        写入的 config dict。
    """
    src = real_dir / "config.json"
    cfg = json.loads(src.read_text())
    before = cfg.get(CONFIG_ONLY_CHANGE)
    cfg[CONFIG_ONLY_CHANGE] = CONFIG_ONLY_CHANGE_VALUE

    # ★特有字段断言（按 model_type 条件化，见 docs/50-37 §三 R-1）
    model_type = cfg.get("model_type")
    if model_type == "deepseek_v4":
        # 表四断言：DSV4 特有字段必须在（doc40 §1.4 / E3-3 / E3-4）
        for key in ("compress_ratios", "compress_rope_theta", "hc_mult", "hc_eps",
                    "hc_sinkhorn_iters", "index_head_dim", "index_n_heads", "index_topk",
                    "num_hash_layers", "o_groups", "sliding_window", "swiglu_limit"):
            assert key in cfg, f"config 缺 DSV4 特有字段: {key}"
        assert len(cfg["compress_ratios"]) >= cfg["num_hidden_layers"], (
            f"compress_ratios 长度 {len(cfg['compress_ratios'])} 小于 num_hidden_layers={cfg['num_hidden_layers']}"
        )
    elif model_type == "glm_moe_dsa":
        # GLM-5.2 特有字段（docs/50-37 §四）：无 compress_ratios/hc_*，
        # 层类型由 indexer_types / mlp_layer_types 逐层给出（长 = num_hidden_layers）。
        n_layers = cfg["num_hidden_layers"]
        assert len(cfg["indexer_types"]) == n_layers, \
            f"indexer_types 应为 {n_layers} 层，实际 {len(cfg['indexer_types'])}"
        assert len(cfg["mlp_layer_types"]) == n_layers, \
            f"mlp_layer_types 应为 {n_layers} 层，实际 {len(cfg['mlp_layer_types'])}"
        assert cfg["first_k_dense_replace"] == 3, "GLM first_k_dense_replace 应为 3"
        for key in ("index_head_dim", "index_n_heads", "index_topk", "qk_head_dim",
                    "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
            assert key in cfg, f"config 缺 GLM 特有字段: {key}"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # 附带文件：tokenizer / generation 等逐字复制（加载器可能要用）
    for extra in ("generation_config.json", "tokenizer_config.json",
                  "tokenizer.json", "special_tokens_map.json", "configuration.json",
                  "quant_model_description.json"):
        s = real_dir / extra
        if s.is_file():
            shutil.copy2(s, out_dir / extra)

    print(f"config.json: 已写（{CONFIG_ONLY_CHANGE}: {before} -> {CONFIG_ONLY_CHANGE_VALUE}）")
    return cfg


# --------------------------------------------------------------------------
# 权重
# --------------------------------------------------------------------------
_DTYPE_MAP = {
    "BF16": "bfloat16", "F16": "float16", "F32": "float32",
    "I8": "int8", "I32": "int32", "I64": "int64", "U8": "uint8", "BOOL": "bool",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
}


def _nbytes(shape: list, dtype: str) -> int:
    """张量字节数（`BF16`/`F16`=2、`F32`/`I32`=4、`I8`/`U8`/`F8_*`=1 …）。"""
    n = 1
    for d in shape:
        n *= d
    size_of = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "I32": 4, "I64": 8,
               "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
    return n * size_of.get(dtype, 2)


def write_sparse_shard(path: Path, entries: list[tuple[str, list, str]]) -> None:
    """手写 `.safetensors`：真 header + **数据体打洞**（全零但不占磁盘）。

    safetensors 布局：`<u64 header_len><header JSON><data>`。
    本函数按真 `(shape, dtype)` 算好各张量的 `data_offsets` 写入 header，
    然后把数据体用 `seek` 定位 + **仅写 1 字节**，其余留作文件洞（sparse）。

    实测收益：1024×4096 int8 张量表观 4.2MB / 实际 **8KB**；
    `safetensors.safe_open` 读回 shape/dtype/sum 全部正确（2026-09-20 容器实测）。

    Args:
        path: 输出分片路径。
        entries: `[(name, shape, dtype), ...]`，顺序即数据体排布顺序。
    """
    header: dict[str, dict] = {}
    offset = 0
    for name, shape, dt in entries:
        nb = _nbytes(shape, dt)
        header[name] = {"dtype": dt, "shape": list(shape),
                        "data_offsets": [offset, offset + nb]}
        offset += nb
    hb = json.dumps(header, separators=(",", ":")).encode()
    # safetensors 要求 header 为 8 字节对齐（用空格补齐）
    pad = (-len(hb)) % 8
    hb += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        if offset:
            f.seek(8 + len(hb) + offset - 1)  # ★跳过数据体 → 形成文件洞
            f.write(b"\0")


def gen_weights(shapes: dict, shard_of: dict, out_dir: Path, mode: str,
                dtype_override: str | None = None) -> None:
    """按真 shape 逐分片生成假权重 `.safetensors`（保持与真模型同分片结构）。

    Args:
        shapes: `name -> (shape, dtype)`。
        shard_of: `name -> 分片文件名`（决定输出分片划分，与真模型一致）。
        out_dir: 输出目录。
        mode: `sparse`（★默认；全零 + 打洞，磁盘 KB 级）/
              `zeros`（全零真实张量，279 GiB）/ `meta`（仅 shape 元数据）。
        dtype_override: 非 None 时统一用该 dtype（调试用）。
    """
    by_shard: dict[str, list[str]] = {}
    for name, shard in shard_of.items():
        by_shard.setdefault(shard, []).append(name)

    index_weight_map: dict[str, str] = {}
    total = len(shards_sorted := sorted(by_shard))
    t0 = time.time()

    if mode == "sparse":
        for i, shard in enumerate(shards_sorted, 1):
            entries = []
            for name in by_shard[shard]:
                shape, dt = shapes[name]
                entries.append((name, shape, dtype_override or dt))
                index_weight_map[name] = shard
            write_sparse_shard(out_dir / shard, entries)
            print(f"  [{i}/{total}] {shard}（sparse）  ({time.time() - t0:.0f}s)", flush=True)
        (out_dir / "quant_model_weights.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": index_weight_map},
                       indent=2) + "\n")
        print(f"权重: 已写 {len(index_weight_map)} 个张量 / {total} 分片（mode=sparse）")
        return

    try:
        import torch
    except ImportError:
        sys.exit("FAIL: zeros/meta 模式需要 torch（请在 mock 容器内运行，镜像自带）")
    from safetensors.torch import save_file

    for i, shard in enumerate(shards_sorted, 1):
        tensors = {}
        for name in by_shard[shard]:
            shape, dt = shapes[name]
            torch_dtype = getattr(torch, dtype_override or _DTYPE_MAP.get(dt, "bfloat16"))
            if mode == "meta":
                tensors[name] = torch.empty(shape, dtype=torch_dtype, device="meta")
            else:
                tensors[name] = torch.zeros(shape, dtype=torch_dtype)
            index_weight_map[name] = shard
        save_file(tensors, str(out_dir / shard))
        del tensors
        print(f"  [{i}/{total}] {shard}  ({time.time() - t0:.0f}s)", flush=True)

    (out_dir / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": index_weight_map},
                   indent=2) + "\n")
    print(f"权重: 已写 {len(index_weight_map)} 个张量 / {total} 分片（mode={mode}）")


# --------------------------------------------------------------------------
# 验收（doc40 §8 E3-1~E3-5c）
# --------------------------------------------------------------------------
def verify(out_dir: Path, cfg: dict, shapes: dict, *, check_output: bool = True) -> None:
    """按 doc40 §8 的 E3-1~E3-5c 逐条自查。

    Args:
        out_dir: 输出目录。
        cfg: 写入的 config dict。
        shapes: 真 `name -> (shape, dtype)`。
        check_output: 是否核对输出 index（`--dry-run` 下输出尚未生成，须置 False）。

    Raises:
        AssertionError: 任一条不符。
    """
    print("\n=== E3 验收自查 ===")
    import re
    model_type = cfg.get("model_type")

    if model_type == "deepseek_v4":
        # E3-1 结构参数全真值
        for key, val in (("num_hidden_layers", 43), ("hidden_size", 4096),
                         ("num_attention_heads", 64), ("head_dim", 512),
                         ("n_routed_experts", 256), ("vocab_size", 129280),
                         ("q_lora_rank", 1024), ("o_lora_rank", 1024)):
            assert cfg[key] == val, f"E3-1 {key}={cfg[key]} != {val}"
        print("E3-1 PASS: 结构参数全真值")

        # E3-3 compress_ratios（自适应支持 43+1=44 或 43+3=46 等多 MTP 层配置）
        cr = cfg["compress_ratios"]
        assert len(cr) >= cfg["num_hidden_layers"] and cr[0] == 0 and cr[1] == 0 and cr[-1] == 0, f"E3-3 异常: {cr[:4]}..{cr[-2:]}"
        assert set(cr) == {0, 4, 128}, f"E3-3 值集异常: {sorted(set(cr))}"
        print(f"E3-3 PASS: compress_ratios 长度 {len(cr)}，值集 {sorted(set(cr))}")

        # E3-5b/c 层类型分布（按真名逐层核对，doc40 §3.1）
        idx = [n for n in shapes if re.match(r"^layers\.\d+\.attn\.indexer\.", n)]
        cmp_ = [n for n in shapes if re.match(r"^layers\.\d+\.attn\.compressor\.", n)]
        tid = [n for n in shapes if re.match(r"^layers\.\d+\.ffn\.gate\.tid2eid$", n)]
        bia = [n for n in shapes if re.match(r"^layers\.\d+\.ffn\.gate\.bias$", n)]
        n_idx_layers = len({n.split(".")[1] for n in idx})
        n_cmp_layers = len({n.split(".")[1] for n in cmp_})
        print(f"E3-5b: indexer 名 {len(idx)}（{n_idx_layers} 层）/ compressor 名 {len(cmp_)}（{n_cmp_layers} 层）")
        print(f"E3-5c: tid2eid {len(tid)} / gate.bias {len(bia)}")
        assert len(tid) == 3, f"E3-5c tid2eid 应 3 个（层 0/1/2），实 {len(tid)}"
        assert len(bia) == 40, f"E3-5c gate.bias 应 40 个（层 3-42），实 {len(bia)}"
        if n_idx_layers:
            assert n_idx_layers == 21, f"E3-5b indexer 层数应 21，实 {n_idx_layers}"
        if n_cmp_layers:
            assert n_cmp_layers == 41, f"E3-5b compressor 层数应 41，实 {n_cmp_layers}"
        print("E3-5b/c PASS: 层类型与 gate 变体分布正确")

    elif model_type == "glm_moe_dsa":
        # GLM-5.2 结构断言（docs/50-37 §四；无 compress_ratios/hc_*）
        n_layers = cfg["num_hidden_layers"]
        assert n_layers == 78, f"GLM num_hidden_layers={n_layers} != 78"
        assert cfg["hidden_size"] == 6144, f"GLM hidden_size={cfg['hidden_size']} != 6144"
        assert cfg["vocab_size"] == 154880, f"GLM vocab_size={cfg['vocab_size']} != 154880"
        print("E3-1 PASS: GLM 结构参数（78 层 / hidden 6144 / vocab 154880）")

        # 层类型分布：mlp_layer_types 3 dense + 75 sparse；indexer_types full/shared
        mlp_types = cfg["mlp_layer_types"]
        n_dense = sum(1 for t in mlp_types if t == "dense")
        assert n_dense == cfg["first_k_dense_replace"] == 3, \
            f"GLM dense 层数={n_dense}（first_k_dense_replace={cfg['first_k_dense_replace']}）应 3"
        idx_types = cfg["indexer_types"]
        n_full = sum(1 for t in idx_types if t == "full")
        n_shared = sum(1 for t in idx_types if t == "shared")
        assert n_full + n_shared == n_layers, f"indexer_types 覆盖 {n_full + n_shared} != {n_layers}"
        print(f"E3-3 PASS: mlp dense={n_dense}/sparse={n_layers - n_dense}；indexer full={n_full}/shared={n_shared}")

    else:
        raise AssertionError(f"verify: 未知 model_type={model_type!r}（仅支持 deepseek_v4 / glm_moe_dsa）")

    # E3-5 张量名与 shape 覆盖（模型无关）
    names = set(shapes)
    assert names, "E3-5 未收集到任何张量"
    print(f"E3-5 PASS: {len(names)} 个真名/真 shape")

    # 输出目录与真 shape 的一致性（逐名核对；--dry-run 下无输出，跳过）
    if check_output:
        out_index = json.loads(
            (out_dir / "quant_model_weights.safetensors.index.json").read_text())
        assert set(out_index["weight_map"]) == names, \
            f"E3-5 输出名集合与真名不一致（差 {len(set(out_index['weight_map']) ^ names)} 个）"
        print("E3-5 PASS: 输出 index 名集合 == 真模型名集合")
    else:
        print("E3-5 SKIP: --dry-run 未写权重，跳过输出核对")


def compare_config(real_dir: Path, out_dir: Path) -> None:
    """E3-2：diff 真/假 config，**应当只有 1 处差异**。"""
    a = json.loads((real_dir / "config.json").read_text())
    b = json.loads((out_dir / "config.json").read_text())
    diffs = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    print(f"\nE3-2 config diff 字段: {sorted(diffs)}")
    assert diffs == {CONFIG_ONLY_CHANGE}, f"E3-2 应只有 {CONFIG_ONLY_CHANGE} 一处差异，实 {sorted(diffs)}"
    print("E3-2 PASS: 仅 max_position_embeddings 一处差异")


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="生成 DSV4 假权重（J3/E3）")
    ap.add_argument("--real", required=True, help="真模型目录（只读）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--mode", default="sparse", choices=("sparse", "zeros", "meta"),
                    help="sparse=全零+打洞（★默认，磁盘 KB 级）；"
                         "zeros=全零真实文件（279GiB，本环境会写爆根盘）；meta=仅 shape")
    ap.add_argument("--dry-run", action="store_true",
                    help="只生成 config + 收集真 shape + 验收，不写权重分片")
    args = ap.parse_args()

    real_dir, out_dir = Path(args.real), Path(args.out)
    if not real_dir.is_dir():
        sys.exit(f"FAIL: 真模型目录不存在: {real_dir}")

    print(f"真模型: {real_dir}")
    print(f"输出:   {out_dir}（mode={args.mode}）\n")

    shapes, shard_of = collect_real_shapes(real_dir)
    cfg = gen_config(real_dir, out_dir)

    if not args.dry_run:
        gen_weights(shapes, shard_of, out_dir, args.mode)

    verify(out_dir, cfg, shapes, check_output=not args.dry_run)
    compare_config(real_dir, out_dir)

    print("\n=== CLI 启动参数（不进 config.json，doc40 §2）===")
    for k, (v, note) in CLI_RELAXABLE.items():
        print(f"  {k} {v}    # 可精简，{note}")
    tokenizer_mode = "deepseek_v4" if cfg.get("model_type") == "deepseek_v4" else cfg.get("model_type")
    print(f"  --tensor-parallel-size 2 / --quantization ascend / --tokenizer-mode {tokenizer_mode}")
    print("  --block-size 32 / --kv-transfer-config MooncakeHybridConnector")
    print("  --enable-prefix-caching --enable-chunked-prefill")
    print("\n完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())