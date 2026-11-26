#!/usr/bin/env python3
# 探针4：① pyarrow import 完整 traceback；② datasets-server /rows JSON 端点对 3 个可 parquet 的 repo 可行性。
import json
import os
import traceback
import urllib.request

M = "https://hf-mirror.com"

print("== pyarrow traceback ==")
try:
    import pyarrow  # noqa: PLC0415
    print("pyarrow OK", pyarrow.__version__)
except Exception:  # noqa: BLE001
    traceback.print_exc()

print("== /rows JSON (len=2) ==")
CASES = [
    ("openai/gsm8k", "main", "test"),
    ("TIGER-Lab/MMLU-Pro", "default", "test"),
    ("Rowan/hellaswag", "default", "validation"),
    ("allenai/arc-c", "ARC-Challenge", "test"),
]
for repo, cfg, split in CASES:
    u = (f"{M}/api/datasets/{repo}/rows?dataset={repo}&config={cfg}"
         f"&split={split}&offset=0&length=2")
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        rows = d.get("rows", [])
        if rows:
            keys = list(rows[0]["row"].keys())
            print(f"{repo} {cfg}/{split} OK rows={len(rows)} keys={keys[:8]}")
        else:
            print(f"{repo} {cfg}/{split} OK but 0 rows")
    except Exception as e:  # noqa: BLE001
        print(f"{repo} {cfg}/{split} ERR {type(e).__name__}: {e}")
print("DONE")
