#!/usr/bin/env python3
"""R5/R7 E2E driver: concurrent long prompts against a tiny GPU block pool.

Runs inside the CPU-only container and talks to the real `vllm serve` over
HTTP (/v1/completions).  Token-id prompts are used so prompt length is exact
and request A / request B never share a prefix (no prefix-cache hits between
them).  Uses urllib only (no third-party deps).

Modes:
  pair    N concurrent requests (PROMPT_LENS csv)
  pair_r  pair + POST /reset_prefix_cache?reset_external=true at RESET_AT_S

Env: PORT, PROMPT_LENS (csv), MAXTOK, OUT, RESET_AT_S, STAGGER_MS.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("PORT", "18731"))
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.environ.get("OUT", "/work/logs/driver.jsonl")
MODE = sys.argv[1] if len(sys.argv) > 1 else "pair"
_lens_raw = os.environ.get("PROMPT_LENS", "auto")
LENS = [int(x) for x in _lens_raw.split(",") if x.strip().isdigit()] if any(
    c.isdigit() for c in _lens_raw) else []
MAXTOK = int(os.environ.get("MAXTOK", "64"))
STAGGER_MS = int(os.environ.get("STAGGER_MS", "0"))
RESET_AT_S = float(os.environ.get("RESET_AT_S", "0") or 0)
TIMEOUT = 900

T0 = time.time()
L = threading.Lock()


def rec(kind, **kw):
    d = {"t": round(time.time() - T0, 3), "kind": kind}
    d.update(kw)
    with L:
        with open(OUT, "a") as fh:
            fh.write(json.dumps(d, default=str) + "\n")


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
    try:
        return code, json.loads(body)
    except Exception:
        return code, {"_raw": body[:500]}


def http_text(path):
    try:
        with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as resp:
            return resp.read().decode("utf-8", "replace")
    except Exception:
        return ""


def plan_from_log():
    """Pick K and prompt length so K prompts fill the hybrid KV pool.

    The engine log prints ``GPU KV cache size: X tokens``.  With K requests
    of ``P = (X//K)//32*32`` tokens the scheduler block pool and every group
    are (nearly) full; the first decode step needs one more block in the
    eff=32 groups, so the second request cannot be allocated and the
    scheduler preempts a running request.
    """
    tag = os.environ.get("TAG", "serve")
    max_len = int(os.environ.get("MAX_MODEL_LEN", "1152"))
    max_batched = int(os.environ.get("MAX_BATCHED", "8192"))
    x = None
    try:
        with open(f"/work/logs/{tag}.log") as fh:
            for line in fh:
                mm = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", line)
                if mm:
                    x = int(mm.group(1).replace(",", ""))
    except Exception:
        return None
    if not x:
        return None
    want_k = int(os.environ.get("PLAN_K", "0") or 0)
    want_p = int(os.environ.get("PLAN_PROMPT", "0") or 0)
    cap = int(os.environ.get("PLAN_MAX_PROMPT", "224") or 224)
    if want_k >= 2 and want_p >= 32:
        return x, want_k, want_p, x - want_k * want_p
    ks = [want_k] if want_k >= 2 else list(range(2, 17))
    for k in ks:
        p = min((x // k) // 32 * 32, cap)
        if p >= 32 and p + MAXTOK <= max_len and k * p <= max_batched:
            return x, k, p, x - k * p
    return None


def make_prompt(idx: int, n: int):
    # distinct id window per request; stay below DSV4 vocab (129280)
    return [1000 + ((idx * 7000 + i) % 120000) for i in range(n)]


def one(idx: int, n_prompt: int, results: list):
    prompt = make_prompt(idx, n_prompt)
    body = {
        "model": "dsv4",
        "prompt": prompt,
        "max_tokens": MAXTOK,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    t = time.time()
    try:
        code, j = http_json(f"{BASE}/v1/completions", body)
        usage = (j or {}).get("usage", {})
        item = {
            "idx": idx,
            "prompt_len": n_prompt,
            "code": code,
            "elapsed_s": round(time.time() - t, 3),
            "usage": usage,
            "choices0_finish": ((j.get("choices") or [{}])[0]).get("finish_reason"),
        }
        results.append(item)
        rec("req_done", **item)
    except Exception as exc:  # noqa: BLE001
        item = {"idx": idx, "prompt_len": n_prompt,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.time() - t, 3)}
        results.append(item)
        rec("req_error", **item)


def reset_thread(stop_evt):
    every = float(os.environ.get("RESET_EVERY_S", "0") or 0)
    flag = os.environ.get("STORE_FLAG", "/work/logs/store_launched.flag")
    delay = float(os.environ.get("RESET_DELAY_S", "2") or 0)
    if os.environ.get("RESET_ON_STORE") == "1":
        t_end = time.time() + 600
        while time.time() < t_end and not os.path.exists(flag) and not stop_evt.is_set():
            time.sleep(0.5)
        rec("store_flag_seen", exists=os.path.exists(flag))
        time.sleep(delay)
    else:
        time.sleep(RESET_AT_S)
    while True:
        try:
            code, j = http_json(
                f"{BASE}/reset_prefix_cache?reset_external=true&reset_running_requests=true",
                None)
            rec("reset_prefix_cache", code=code, body=str(j)[:300])
        except Exception as exc:  # noqa: BLE001
            rec("reset_prefix_cache_error", err=f"{type(exc).__name__}: {exc}")
        if every <= 0 or stop_evt.is_set():
            return
        time.sleep(every)


def main():
    global LENS
    open(OUT, "a").close()
    results: list = []
    plan = plan_from_log()
    if plan is None and not LENS:
        LENS = [704, 704]  # fallback for ~44 blocks (--kv-cache-memory-bytes 800MB)
        rec("plan_fallback", lens=LENS)
    if plan is not None and (not LENS or LENS == [0] or os.environ.get("PLAN", "0") == "1"):
        n, k, plen, free = plan
        LENS = [plen] * k
        rec("plan", num_gpu_blocks=n, k=k, prompt_len=plen, free_blocks=free)
    rec("driver_start", mode=MODE, lens=LENS, maxtok=MAXTOK,
        stagger_ms=STAGGER_MS, reset_at_s=RESET_AT_S)
    stop_evt = threading.Event()
    if MODE == "pair_r" or RESET_AT_S > 0 or os.environ.get("RESET_ON_STORE") == "1":
        threading.Thread(target=reset_thread, args=(stop_evt,), daemon=True).start()
    ths = []
    for i, n in enumerate(LENS):
        th = threading.Thread(target=one, args=(i, n, results))
        th.start()
        ths.append(th)
        if STAGGER_MS:
            time.sleep(STAGGER_MS / 1000.0)
    for th in ths:
        th.join()
    stop_evt.set()
    try:
        code, txt = http_json(f"{BASE}/metrics", None, method="GET")
        raw = txt.get("_raw", "") if isinstance(txt, dict) else ""
        lines = [ln for ln in raw.splitlines()
                 if "num_preemptions" in ln or "num_requests_running" in ln]
        rec("metrics", code=code, lines=lines[:20])
    except Exception as exc:  # noqa: BLE001
        rec("metrics_error", err=f"{type(exc).__name__}: {exc}")
    rec("driver_done", results=results)


if __name__ == "__main__":
    main()
