#!/usr/bin/env python3
# 探针：确认 P2a 数据获取可行通道（容器内跑）。
# 路径A = hf-mirror resolve parquet；路径B = datasets-server parquet API(经 hf-mirror)；路径C = datasets 库 load_dataset。
import json
import os
import urllib.error
import urllib.request

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
M = "https://hf-mirror.com"

def head(url):
    try:
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.headers.get("Content-Length", "?")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, ""

def get(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read(400).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(200).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, str(e)[:100]

print("== A: resolve parquet ==")
for p in ["data/test-00000-of-00001.parquet",
          "gsm8k/test-00000-of-00001.parquet",
          "main/test-00000-of-00001.parquet"]:
    print(f"  {p} ->", head(f"{M}/datasets/openai/gsm8k/resolve/main/{p}"))

print("== B: datasets-server parquet api ==")
for u in [f"{M}/api/datasets/openai/gsm8k/parquet",
          f"{M}/api/datasets/openai/gsm8k",
          "https://datasets-server.huggingface.co/parquet?dataset=openai/gsm8k"]:
    st, body = get(u)
    print(f"  {u}\n    status={st} body={body[:200]!r}")

print("== C: datasets 库 ==")
try:
    import datasets  # noqa: PLC0415
    print(f"  datasets.__version__ = {datasets.__version__}")
    ds = datasets.load_dataset("openai/gsm8k", "main", split="test", download_mode="force_redownload", streaming=True)
    row = next(iter(ds))
    print(f"  load_dataset OK sample keys={list(row.keys())} q={str(row.get('question'))[:60]!r}")
except Exception as e:  # noqa: BLE001
    print(f"  datasets lib FAIL: {type(e).__name__}: {e}")
print("DONE")
