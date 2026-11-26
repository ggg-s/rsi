#!/usr/bin/env python3
# 探针5：候选 ARC-Challenge 镜像 repo 的 /parquet API（挑一个 200 可下载的）。
import json
import urllib.request

M = "https://hf-mirror.com"
REPOS = [
    "allenai/ai2_arc",
    "cais/arc_c",
    "Intel/arc-c",
    "yangwang825/arc_c",
    "openai/gsm8k",  # 对照组（已知 200）
    "cais/mmlu",
]
for repo in REPOS:
    u = f"{M}/api/datasets/{repo}/parquet"
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        cfgs = list(d.keys())
        first = cfgs[0] if cfgs else None
        splits = list((d.get(first) or {}).keys()) if first else []
        print(f"{repo}: OK cfgs={cfgs[:5]} first={first} splits={splits[:5]}")
    except Exception as e:  # noqa: BLE001
        print(f"{repo}: ERR {type(e).__name__}: {e}")
print("DONE")
