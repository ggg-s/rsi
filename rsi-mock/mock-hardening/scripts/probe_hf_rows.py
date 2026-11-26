#!/usr/bin/env python3
# 探针2：datasets-server /splits + /rows JSON 端点（hf-mirror 镜像）。
import json
import urllib.request

M = "https://hf-mirror.com"
REPOS = ["openai/gsm8k", "openai/humaneval", "TIGER-Lab/MMLU-Pro",
         "allenai/arc-c", "Rowan/hellaswag"]

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")

for repo in REPOS:
    print(f"== {repo} ==")
    try:
        body = get(f"{M}/api/datasets/{repo}/splits?dataset={repo}")
        d = json.loads(body)
        for s in d.get("splits", []):
            print("   split:", s.get("config"), "/", s.get("split"), "num_rows=", s.get("num_rows"))
    except Exception as e:  # noqa: BLE001
        print(f"   splits ERROR {type(e).__name__}: {e}")
print("DONE")
