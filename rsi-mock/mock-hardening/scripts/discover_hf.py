#!/usr/bin/env python3
# 临时侦查：列 5 个 P2a HF dataset repo 的真实文件树（hf-mirror tree API），供修正 fetch_p2a_mini。
import json
import urllib.request

REPOS = ["openai/gsm8k", "openai/humaneval", "TIGER-Lab/MMLU-Pro",
         "allenai/arc-c", "Rowan/hellaswag"]

for repo in REPOS:
    url = f"https://hf-mirror.com/api/datasets/{repo}/tree/main?recursive=true"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = json.loads(r.read().decode())
        files = [x["path"] for x in data if x.get("type") == "file"]
        keep = [f for f in files if f.endswith((".jsonl", ".json", ".csv", ".parquet"))]
        print(f"== {repo} ==  total_files={len(files)}")
        for f in keep[:60]:
            print("   ", f)
    except Exception as e:  # noqa: BLE001
        print(f"== {repo} == ERROR {type(e).__name__}: {e}")
print("DONE")
