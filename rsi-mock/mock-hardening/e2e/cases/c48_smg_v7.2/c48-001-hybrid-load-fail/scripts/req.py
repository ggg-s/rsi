#!/usr/bin/env python3
"""POST one /v1/completions request to a local mock prefiller and dump JSON."""
import json
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
n_words = int(sys.argv[2])
out = sys.argv[3]
model = sys.argv[4] if len(sys.argv) > 4 else "glm-5"

prompt = "hello world " * n_words
body = {
    "model": model,
    "prompt": prompt,
    "max_tokens": 1,
    "temperature": 0.0,
    "stream": False,
}
data = json.dumps(body).encode()
req = urllib.request.Request(
    "http://127.0.0.1:%d/v1/completions" % port,
    data=data,
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
rec = {"port": port, "model": model, "n_words": n_words}
try:
    with urllib.request.urlopen(req, timeout=1800) as resp:
        raw = resp.read()
        rec["status"] = resp.status
        rec["body"] = raw.decode("utf-8", "replace")[:4000]
except urllib.error.HTTPError as exc:
    rec["status"] = exc.code
    rec["body"] = exc.read().decode("utf-8", "replace")[:4000]
except Exception as exc:  # noqa: BLE001
    rec["status"] = None
    rec["error"] = repr(exc)
rec["elapsed_s"] = round(time.time() - t0, 3)

try:
    parsed = json.loads(rec.get("body") or "{}")
    rec["usage"] = parsed.get("usage")
    rec["choices"] = parsed.get("choices")
except Exception:
    pass
with open(out, "w", encoding="utf-8") as fh:
    json.dump(rec, fh, ensure_ascii=False, indent=2)
print(json.dumps({k: rec.get(k) for k in ("status", "usage", "elapsed_s", "error")}))
