#!/usr/bin/env python3
# 层2 数据预处 —— 从 raw 数据集 + 固定 seed 抽 N 样本 → mini.jsonl（阶段2，#460）。
#
# mini.jsonl 每行: {"input": <prompt>, "golden": <答案(仅记录)>, "meta": {...}}
#   meta.target_tokens（可选）: 该样本预期 prompt 长度（长域 bench 判据依据）。
#   meta.dialogue（可选，多轮对话 bench）: [{"role": "user"|"assistant", "content": "..."} ...]，
#       chat 场景（builder2/4）用此字段构造 /v1/chat/completions messages；有 dialogue 则 input 可为空/摘要。
#
# ## bench_manifest.tsv 各 bench 的 raw 数据形态（data_src/data_path）
#   通用 loader 支持：json / jsonl / jsonl.gz / csv；若装了 pandas 也支持 parquet/dataset dir。
#   --prompt-field / --golden-field / --id-field 指定字段（缺省自动猜：prompt/question/input/text…）。
#
# ## 用法
#   python3 build_mini_benches.py --bench gsm8k \
#     --raw tb/golden/gsm8k/test.jsonl --out tb/golden/gsm8k/mini.jsonl \
#     --sample 24 --seed 42
#   # 长域：meta 带 target_tokens（如 RULER 长序列）
#   python3 build_mini_benches.py --bench ruler --raw ... --out ... \
#     --sample 8 --seed 42 --text-length 65536
#
# 确定性：同一 raw + seed ⟹ 同一 mini.jsonl（可复现；数据漂移只影响 raw 侧）。
import argparse
import gzip
import json
import os
import random

PROMPT_KEYS = ("prompt", "question", "input", "text", "problem", "instruction", "query")
GOLDEN_KEYS = ("golden", "answer", "output", "response", "label", "correct_letter", "target")


def load_records(path):
    """generic loader：.json/.jsonl/.jsonl.gz/.csv；目录则取其中第一个数据文件。"""
    if os.path.isdir(path):
        for cand in ("test.jsonl", "test.json", "train.jsonl", "valid.jsonl",
                     "data.jsonl", "dataset.jsonl"):
            p = os.path.join(path, cand)
            if os.path.isfile(p):
                return load_records(p)
        # parquet/dataset (huggingface 目录)；有 pandas 才支持
        try:
            import pandas as pd  # type: ignore
            rows = pd.read_parquet(path)
            return rows.to_dict("records")
        except Exception:  # noqa: BLE001
            files = sorted(os.listdir(path))
            if files:
                return load_records(os.path.join(path, files[0]))
            return []
    if path.endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    if path.endswith(".jsonl.gz"):
        f = gzip.open(path, "rt", encoding="utf-8")
    elif path.endswith(".jsonl") or path.endswith(".ndjson"):
        f = open(path, encoding="utf-8")
    else:
        f = None
    if f is not None:
        recs = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, list):
                recs.extend(obj)   # 兼容整文件其实是 JSON 数组的形态
            else:
                recs.append(obj)
        f.close()
        return recs
    if path.endswith(".csv"):
        import csv
        return list(csv.DictReader(open(path, encoding="utf-8")))
    return []


def _pick(d, keys):
    for k in keys:
        if isinstance(d, dict):
            if k in d and d[k] is not None:
                return d[k]
        else:
            return d
    return None


def _extract_dialogue(rec, field="dialogue"):
    """从 raw 记录抽多轮对话数组（MT-Bench/Arena-Hard 形态：多轮 user/assistant 交替）。

    raw 常见形态：rec[field] 为 [{"user": "...", "assistant": "..."}, ...] 轮次对
      （MT-Bench 的 turns 两轮；Arena-Hard 的 turns 多轮）。
    统一转成 [{"role": ..., "content": ...}] 交替数组；无法识别则返回 None。
    """
    raw = _pick(rec, [field]) if isinstance(rec, dict) else None
    if not raw or not isinstance(raw, list):
        return None
    out = []
    for turn in raw:
        if isinstance(turn, dict):
            # OpenAI 消息数组形态：[{"role":"user"|"assistant","content":...}, ...]
            # （Arena-Hard convs、多模态 content 为 list 时抽取文本）
            if isinstance(turn.get("role"), str):
                content = turn.get("content")
                if isinstance(content, list):
                    parts = []
                    for x in content:
                        if isinstance(x, dict):
                            if isinstance(x.get("text"), str):
                                parts.append(x["text"])
                        elif isinstance(x, str):
                            parts.append(x)
                    content = " ".join(parts)
                if isinstance(content, str) and content.strip():
                    out.append({"role": turn["role"], "content": content.strip()})
                continue
            # 轮次对形态：[{"user": "...", "assistant": "..."}, ...]（MT-Bench tbl 两轮）
            for role, key in (("user", ("user", "from")), ("assistant", ("assistant", "content", "message"))):
                val = None
                for k in key:
                    if k in turn and isinstance(turn[k], str) and turn[k].strip():
                        val = turn[k].strip()
                        break
                if val is not None:
                    out.append({"role": role, "content": val})
        elif isinstance(turn, str):
            out.append({"role": "user" if len(out) % 2 == 0 else "assistant", "content": turn.strip()})
    if not out:
        return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt-field", default=None)
    ap.add_argument("--golden-field", default=None)
    ap.add_argument("--dialogue-field", default="dialogue",
                    help="多轮对话字段名（MT-Bench/Arena-Hard tbl turns）；抽到则写 meta.dialogue")
    ap.add_argument("--text-length", type=int, default=0,
                    help=">0 时把 prompt 截/补到该长度，并记 meta.target_tokens=text_length（长域 bench）")
    args = ap.parse_args()

    records = load_records(args.raw)
    if not records:
        print(f"[mini] FAIL {args.bench}: raw 无记录 {args.raw}")
        return 1
    rng = random.Random(args.seed)
    sample_ids = rng.sample(range(len(records)), min(args.sample, len(records)))
    out = []
    for i in sample_ids:
        rec = records[i]
        p = _pick(rec, [args.prompt_field] if args.prompt_field else PROMPT_KEYS)
        g = _pick(rec, [args.golden_field] if args.golden_field else GOLDEN_KEYS)
        if isinstance(p, list):
            p = "\n".join(str(x) for x in p)
        p = str(p or "")
        if args.text_length > 0:
            p = (p * (args.text_length // max(len(p), 1) + 1))[:args.text_length]
        meta = {"seed": args.seed, "source_i": i}
        if args.text_length > 0:
            meta["target_tokens"] = args.text_length
        if args.dialogue_field:
            dlg = _extract_dialogue(rec, args.dialogue_field)
            if dlg:
                meta["dialogue"] = dlg
                if not p:
                    p = dlg[-1].get("content", "") if dlg else ""
        out.append({"input": p, "golden": str(g if g is not None else ""), "meta": meta})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    lens = [len(x["input"]) for x in out]
    n_dlg = sum(1 for x in out if x["meta"].get("dialogue"))
    print(f"[mini] {args.bench}: raw={len(records)} → mini={len(out)} "
          f"(chars min={min(lens)} max={max(lens)} dialogue={n_dlg}) → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
