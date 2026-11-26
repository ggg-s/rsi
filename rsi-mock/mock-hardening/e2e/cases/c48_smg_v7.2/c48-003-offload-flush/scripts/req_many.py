#!/usr/bin/env python3
"""Fire N concurrent /v1/completions with long prompts to force preemption.

Usage: req_many.py PORT N WORDS MAXTOKENS OUT [MODEL]
Distinct per-request prefix words avoid prefix-cache dedup so each request
allocates its own GPU blocks (more KV pressure -> preemption).
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
n = int(sys.argv[2])
words = int(sys.argv[3])
max_tokens = int(sys.argv[4])
out = sys.argv[5]
model = sys.argv[6] if len(sys.argv) > 6 else "glm-5"

results = []
lock = threading.Lock()


def one(i):
    # unique leading token per request to defeat prefix sharing
    prompt = ("req%d " % i) + ("hello world " * words)
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": False, "ignore_eos": True}
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/completions" % port, data=data,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    rec = {"i": i, "words": words, "max_tokens": max_tokens}
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            b = r.read()
            rec.update(status=r.status, dt=round(time.time() - t0, 3),
                       body=b.decode("utf-8", "replace")[:400])
    except urllib.error.HTTPError as e:
        rec.update(status=e.code, dt=round(time.time() - t0, 3),
                   body=e.read().decode("utf-8", "replace")[:400])
    except Exception as e:
        rec.update(status="ERR", dt=round(time.time() - t0, 3), body=repr(e))
    with lock:
        results.append(rec)
        print("REQ %d status=%s dt=%s" % (i, rec.get("status"), rec.get("dt")), flush=True)


ths = [threading.Thread(target=one, args=(i,)) for i in range(n)]
for t in ths:
    t.start()
    time.sleep(0.15)  # stagger arrivals a touch
for t in ths:
    t.join()
with open(out, "w") as f:
    json.dump(sorted(results, key=lambda x: x["i"]), f, indent=1)
print("WROTE", out, flush=True)
