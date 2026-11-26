#!/usr/bin/env python3
# 层2 P2a 数据抓取 v2（E2E 分层验证，#460）—— 通用 parquet API 通道。
# 容器内：env -u MOCK_AUTOLOAD -u PYTHONPATH python3 /mock_910b/scripts/fetch_p2a_mini.py [bench,...]
#
# 通道（实证 2026-10-23）：
#   1) GET https://hf-mirror.com/api/datasets/<repo>/parquet → 各 config×split 的 parquet URL 清单
#      （datasets-server 镜像；script-based 数据集如 openai/gsm8k 也能实例化到 parquet）；
#   2) 下载 parquet（URL 主机 huggingface.co → hf-mirror.com 改写），pandas 读 → 归一化 → build_mini_benches 抽 mini。
# 产物：tb/golden/<bench>/{raw/*.parquet, raw.jsonl, mini.jsonl(=manifest data_path)}。
import json
import os
import subprocess
import sys
import urllib.request

M = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
ROOT = "/mock_910b"
# bench -> (repo, config, split, sample_n)
#   ● gsm8k/mmlu_pro/hellaswag：官方 repo（/parquet API 实证 200）
#   ● arc_c：官方 allenai/arc-c 的 /parquet 401（repo 级限制）⟹ 用镜像 allenai/ai2_arc（同 ARC-Challenge test 数据，实证 200）
#   ● humaneval：官方 openai/humaneval /parquet 401 ⟹ 不经容器（由本地 GitHub 克隆 human-eval 处理，见 fetch_p2a_mini 注释）
SPECS = {
    "gsm8k":     ("openai/gsm8k",       "main",           "test",       24),
    "mmlu_pro":  ("TIGER-Lab/MMLU-Pro", "default",        "test",       24),
    "arc_c":     ("allenai/ai2_arc",    "ARC-Challenge", "test",       24),
    "hellaswag": ("Rowan/hellaswag",    "default",        "validation", 24),
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "mock-910b-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def pick_split(splits, pref):
    if pref in splits:
        return pref
    for cand in ("test", "validation", "val"):
        if cand in splits:
            return cand
    return next(iter(splits)) if splits else None


def absparquet(repo, config, split):
    """datasets-server parquet API → 选一个 parquet URL（主机改写到 hf-mirror）。"""
    idx = json.loads(get(f"{M}/api/datasets/{repo}/parquet").decode("utf-8"))
    if config is None:
        config = next(iter(idx.keys()))
    elif config not in idx:
        config = next(iter(idx.keys()))
    urls = idx.get(config, {}).get(split)
    if not urls:
        split = pick_split(idx.get(config, {}).keys(), split)
        urls = idx.get(config, {}).get(split)
    if not urls:
        return None, config, split
    return urls[0].replace("https://huggingface.co", M), config, split


def _as_list(x):
    """parquet 列常是 numpy/arrow 数组 ⟹ 统一成 list（防 `if arr` 歧义真值）。"""
    if x is None:
        return []
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, dict):
        return list(x.get("text") or x.get("label") or [])
    return [x]


def normalize(bench, rec):
    def _get(*keys):
        for k in keys:
            if isinstance(rec, dict) and rec.get(k) is not None:
                return rec[k]
        return None
    if bench == "hellaswag":
        p = _get("ctx") or ""
        g = _get("label", "activity_label")
        return str(p), (str(g) if g is not None else None)
    if bench == "arc_c":
        p = _get("question") or ""
        ch = _get("choices")
        if isinstance(ch, dict):
            texts = _as_list(ch.get("text"))
            if texts:
                p = f"{p}\n" + "\n".join(str(t) for t in texts)
        g = _get("answerKey", "answer", "label")
        return str(p), (str(g) if g is not None else None)
    if bench == "mmlu_pro":
        p = _get("question") or ""
        opts = _as_list(_get("options", "choices"))
        if opts:
            p = f"{p}\n" + "\n".join(str(o) for o in opts)
        g = _get("answer", "answer_index")
        return str(p), (str(g) if g is not None else None)
    p = _get("prompt", "question", "input", "text", "problem", "instruction", "query") or ""
    g = _get("golden", "answer", "output", "response", "label", "correct_letter", "target")
    return str(p), (str(g) if g is not None else None)


def main():
    try:
        import pandas as pd  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        print(f"[fetch] FAIL pandas 不可用: {e}")
        return 1
    want = [b for b in os.getenv("BENCHES", "").split(",") if b] or list(SPECS)
    rc_all = 0
    for bench in want:
        if bench not in SPECS:
            print(f"[fetch] {bench} 未知"); rc_all = 1; continue
        repo, cfg_pref, split_pref, sample = SPECS[bench]
        out = f"{ROOT}/tb/golden/{bench}"
        os.makedirs(f"{out}/raw", exist_ok=True)
        try:
            url, cfg, split = absparquet(repo, cfg_pref, split_pref)
        except Exception as e:  # noqa: BLE001
            print(f"[fetch] {bench} FAIL parquet API: {type(e).__name__}: {e}")
            rc_all = 1; continue
        if not url:
            print(f"[fetch] {bench} FAIL 无 {cfg}/{split} parquet"); rc_all = 1; continue
        raw = f"{out}/raw/{bench}__{cfg}__{split}.parquet"
        try:
            open(raw, "wb").write(get(url))
            print(f"[fetch] {bench} 下载 {cfg}/{split} {os.path.getsize(raw)} B")
            recs = pd.read_parquet(raw).to_dict("records")
        except Exception as e:  # noqa: BLE001
            print(f"[fetch] {bench} FAIL 下载/读 parquet: {type(e).__name__}: {e}")
            rc_all = 1; continue
        norm = [{"input": p, "golden": g or "",
                 "meta": {"source": f"{repo}@{cfg}/{split}", "source_i": i}}
                for i, (p, g) in enumerate(normalize(bench, r) for r in recs) if p]
        if not norm:
            print(f"[fetch] {bench} FAIL 归一化 0 条"); rc_all = 1; continue
        with open(f"{out}/raw.jsonl", "w", encoding="utf-8") as f:
            for x in norm:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        mini = f"{out}/mini.jsonl"
        r = subprocess.run(
            [sys.executable, f"{ROOT}/mock_packages/bench/build_mini_benches.py",
             "--bench", bench, "--raw", f"{out}/raw.jsonl",
             "--out", mini, "--sample", str(sample), "--seed", "42"],
            capture_output=True, text=True)
        st = (r.stdout or r.stderr).strip()
        if r.returncode != 0 or not os.path.isfile(mini):
            print(f"[fetch] {bench} FAIL build_mini_benches rc={r.returncode}: {st}")
            rc_all = 1; continue
        n = sum(1 for _ in open(mini, encoding="utf-8"))
        empty = sum(1 for ln in open(mini, encoding="utf-8")
                    if not json.loads(ln).get("input"))
        print(f"[fetch] {bench} OK mini={n} 条 empty={empty} -> {mini}")
        if n == 0 or empty:
            rc_all = 1
    print(f"[fetch] DONE rc={rc_all}")
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
