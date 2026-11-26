#!/usr/bin/env python3
"""R11 E2E driver: construct a *load* (CPU->GPU) KV block transfer.

Problem: `SimpleCPUOffloadScheduler.get_num_new_matched_tokens` only looks for
CPU hits from `num_computed_tokens` onward, i.e. **after** whatever the GPU
prefix cache already matched.  With a healthy GPU prefix cache the same prompt
is served from GPU and the CPU hit is squeezed to 0.

Construction:
  A  one seeded prompt of A_LEN tokens (its KV gets offloaded to the CPU pool)
  B  batches of *distinct* long prompts whose sole job is to churn the GPU
     block pool (kv-cache-memory-bytes is small) so A's blocks are evicted from
     the GPU prefix cache while still resident in the much larger CPU pool
  C  replay A **verbatim** (same token ids) -> GPU hit should drop to 0 and the
     CPU prefix hit should become > 0 -> scheduler emits load_cpu_blocks and the
     worker issues a real H2D `swap_blocks_batch` in `get_finished()`.
  D  control: a never-seen prompt -> cpu_hit must be 0 (no load)

Token-id prompts (no tokenizer drift).  Prompt total is kept < 255 tokens
(known mock slot-mapping bound measured in W2).  Short client timeout so a
stuck engine cannot burn 15 minutes.

Env: PORT, OUT, R11_LIVE, A_LEN, FLOOD_LEN, BATCH, NBATCH, MAXTOK_A,
     MAXTOK_F, MAXTOK_R, TIMEOUT, TAG.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("PORT", "18732"))
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.environ.get("OUT", "/work/logs/driver.jsonl")
R11_LIVE = os.environ.get("R11_LIVE", "/work/logs/r11.jsonl")
TAG = os.environ.get("TAG", "serve")
A_LEN = int(os.environ.get("A_LEN", "224"))
FLOOD_LEN = int(os.environ.get("FLOOD_LEN", "224"))
BATCH = int(os.environ.get("BATCH", "3"))
NBATCH = int(os.environ.get("NBATCH", "8"))
MAXTOK_A = int(os.environ.get("MAXTOK_A", "3"))
MAXTOK_F = int(os.environ.get("MAXTOK_F", "2"))
MAXTOK_R = int(os.environ.get("MAXTOK_R", "2"))
TIMEOUT = float(os.environ.get("TIMEOUT", "150"))
CTRL_IDX = int(os.environ.get("CTRL_IDX", "1234"))

T0 = time.time()
L = threading.Lock()
RESULTS = []


def rec(kind, **kw):
    d = {"t": round(time.time() - T0, 3), "kind": kind, "tag": TAG}
    d.update(kw)
    with L:
        with open(OUT, "a") as fh:
            fh.write(json.dumps(d, default=str) + "\n")


def make_prompt(idx: int, n: int):
    """Deterministic, per-idx-disjoint token ids (same as W2 driver)."""
    return [1000 + ((idx * 7000 + i) % 120000) for i in range(n)]


def http_json(url, payload, method="POST"):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            body = resp.read().decode("utf-8", "replace")
            code = resp.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        code = exc.code
    except Exception as exc:  # noqa: BLE001
        return -1, {"_error": f"{type(exc).__name__}: {exc}"}
    try:
        return code, json.loads(body)
    except Exception:
        return code, {"_raw": body[:800]}


def one(label: str, idx: int, n_prompt: int, max_tokens: int):
    prompt = make_prompt(idx, n_prompt)
    body = {
        "model": "dsv4",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    t = time.time()
    code, j = http_json(f"{BASE}/v1/completions", body)
    usage = (j or {}).get("usage", {}) if isinstance(j, dict) else {}
    item = {
        "label": label,
        "idx": idx,
        "prompt_len": n_prompt,
        "max_tokens": max_tokens,
        "prompt_head": prompt[:3],
        "code": code,
        "elapsed_s": round(time.time() - t, 3),
        "usage": usage,
        "finish": ((j.get("choices") or [{}])[0]).get("finish_reason")
        if isinstance(j, dict) else None,
        "err": None if isinstance(j, dict) and "_error" not in j else str(j)[:400],
    }
    RESULTS.append(item)
    rec("req_done", **item)
    return item


def count_probe_loads():
    """Count real H2D copy events recorded by r11_probe in the engine process."""
    n = 0
    try:
        with open(R11_LIVE, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"kind":"copy_done","dir":"load"' in line:
                    n += 1
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001
        pass
    return n


def count_probe_prefix_hits():
    hits = []
    try:
        with open(R11_LIVE, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"kind":"prefix_match"' not in line:
                    continue
                try:
                    j = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                hits.append({
                    "req": j.get("req"),
                    "num_tokens": j.get("num_tokens"),
                    "computed": j.get("computed"),
                    "cpu_hit": j.get("cpu_hit"),
                    "max_hit_len": j.get("max_hit_len"),
                })
    except FileNotFoundError:
        pass
    return hits


def health_ok() -> bool:
    code, j = http_json(f"{BASE}/health", None, method="GET")
    return code == 200


def main():
    open(OUT, "a").close()
    rec("driver_start", a_len=A_LEN, flood_len=FLOOD_LEN, batch=BATCH,
        nbatch=NBATCH, maxtok_a=MAXTOK_A, maxtok_f=MAXTOK_F,
        maxtok_r=MAXTOK_R, timeout=TIMEOUT)

    deadline = time.time() + 60
    while time.time() < deadline and not health_ok():
        time.sleep(1.0)

    # ---- phase A: seed one prompt, let it be offloaded D2H ----
    a = one("A", 0, A_LEN, MAXTOK_A)
    if a["code"] != 200:
        rec("abort", why="phase A failed", detail=a)
        rec("driver_done", results=RESULTS)
        return 1
    time.sleep(1.0)

    # ---- phase B/C: flood the GPU pool, replay A, look for the load ----
    triggered = False
    attempt = 0
    for batch in range(NBATCH):
        for j in range(BATCH):
            idx = 1 + batch * BATCH + j
            one(f"flood{batch}.{j}", idx, FLOOD_LEN, MAXTOK_F)
        attempt = batch + 1
        r = one(f"replay{attempt}", 0, A_LEN, MAXTOK_R)
        loads = count_probe_loads()
        pm = count_probe_prefix_hits()
        rec("attempt", attempt=attempt, replay_code=r["code"], loads=loads,
            last_prefix=None if not pm else pm[-1])
        if loads > 0:
            triggered = True
            break

    # ---- phase D: control -- a never-seen prompt must not hit the CPU pool ----
    if os.environ.get("SKIP_CONTROL", "0") == "1":
        rec("control_skipped", loads=count_probe_loads())
    else:
        ctrl = one("control_fresh", CTRL_IDX, FLOOD_LEN, 1)
        pm = count_probe_prefix_hits()
        rec("control", code=ctrl["code"], loads=count_probe_loads(),
            last_prefix=None if not pm else pm[-1])

    rec("prefix_matches", rows=count_probe_prefix_hits())
    rec("driver_done", triggered=triggered, attempts=attempt,
        loads=count_probe_loads(), results=RESULTS)
    print(json.dumps({"triggered": triggered, "attempts": attempt,
                      "loads": count_probe_loads(),
                      "prefix": count_probe_prefix_hits()[-6:]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
