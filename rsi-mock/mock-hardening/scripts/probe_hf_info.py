#!/usr/bin/env python3
# 探针3：hf-mirror info 端点 → siblings（真实物理文件路径），解决 humaneval/arc_c 的文件发现。
import json
import urllib.request

M = "https://hf-mirror.com"
REPOS = ["openai/humaneval", "allenai/arc-c"]

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")

for repo in REPOS:
    print(f"== {repo} ==")
    try:
        d = json.loads(get(f"{M}/api/datasets/{repo}"))
        siblings = d.get("siblings") or []
        print(f"   sibling_count={len(siblings)}")
        for s in siblings:
            p = s.get("rfilename", "")
            if p.endswith((".jsonl", ".json", ".csv", ".parquet", ".gz")):
                print("   file:", p, s.get("size", ""))
        print("   default_config:", d.get("default"))
    except Exception as e:  # noqa: BLE001
        print(f"   ERROR {type(e).__name__}: {e}")
print("DONE")
