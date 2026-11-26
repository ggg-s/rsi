#!/usr/bin/env python3
"""HTTP-level E2E driver for the simple_kv_offload defects (runs in-container).

Talks to the real vLLM OpenAI server on 127.0.0.1 via /v1/completions using
explicit token id prompts (exact token counts, no tokenizer dependence).

MODE env selects the case:
  r1          A(A_LEN, shared base) -> FILLERS distinct requests -> B(same prefix)
  r1_control  A(A_LEN, base 70000)  -> FILLERS distinct requests -> B(base 61000)
  r1_ext      like r1 but B = A's prefix + B_EXTRA novel tokens (remainder >= 1 G1 page)
  r2          prompt 120 + 10 generated (G0 page0=128 stays partial when scanned)
  r2_control  prompt 128 + 4  generated (page0 already full at first scan)
  r3          prompt 380 + 4  generated (total 384 = 3x128, finishes on boundary)
  r3_control  prompt 380 + 5  generated (total 385, boundary crossed pre-finish)
  r3_prefill  prompt 384 + 3  generated (page2 already full before finish; +ctrl)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

PORT = os.environ.get("PORT", "18080")
URL = f"http://127.0.0.1:{PORT}/v1/completions"
MODE = os.environ.get("MODE", "r1")
TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "600"))
OUT = os.environ.get("CASE_OUT", f"/work/logs/case_{MODE}.jsonl")


def pids(n: int, base: int) -> list[int]:
    # Deterministic, in-vocab (129280), non-special token ids.
    return [(base + i * 7) % 120000 + 100 for i in range(n)]


def post(ids: list[int], max_tokens: int, tag: str) -> dict:
    body = {
        "model": "dsv4",
        "prompt": ids,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": False,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    code = -1
    text = ""
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            code = resp.status
            text = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        code = exc.code
        text = exc.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        code = -1
        text = f"{type(exc).__name__}: {exc}"
    rec = {
        "tag": tag,
        "mode": MODE,
        "prompt_len": len(ids),
        "max_tokens": max_tokens,
        "http": code,
        "elapsed": round(time.time() - t0, 2),
        "body": text[:1200],
    }
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("tag", "http", "elapsed", "prompt_len", "max_tokens")}),
          flush=True)
    return rec


def usage_body(rec: dict) -> dict | None:
    try:
        return json.loads(rec["body"]).get("usage")
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    try:
        os.remove(OUT)
    except FileNotFoundError:
        pass
    print(f"[driver] mode={MODE} url={URL}", flush=True)

    if MODE in ("r1", "r1_control"):
        fillers = int(os.environ.get("FILLERS", "8"))
        a_len = int(os.environ.get("A_LEN", "512"))
        f_len = int(os.environ.get("FILLER_LEN", "384"))
        # Distinct token bases per mode so runs in one server never share
        # a cached prefix; only the *reuse* B of the r1 case shares A's prefix.
        a_base = 0 if MODE == "r1" else 70000
        a = pids(a_len, a_base)
        post(a, 4, f"A_{a_len}")
        for i in range(fillers):
            post(pids(f_len, 20000 + i * 1000), 1, f"filler_{i}")
        b = pids(a_len, a_base) if MODE == "r1" else pids(a_len, 61000)
        rec = post(b, 4, f"B_{a_len}")
        print(f"[driver] B status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r1_ext":
        # Same prefix reuse as r1, but B = A's full prefix + B_EXTRA novel
        # tokens.  With B longer than one G1 logical page beyond the GPU hit,
        # the offload remainder window becomes >= 4096, so the ratio-128 group
        # can actually return a matched block (the r1 window is 4095 < 4096).
        fillers = int(os.environ.get("FILLERS", "3"))
        a_len = int(os.environ.get("A_LEN", "8192"))
        f_len = int(os.environ.get("FILLER_LEN", "8192"))
        extra = int(os.environ.get("B_EXTRA", "1024"))
        a = pids(a_len, 0)
        post(a, 4, f"XA_{a_len}")
        for i in range(fillers):
            post(pids(f_len, 20000 + i * 1000), 1, f"Xfiller_{i}")
        b = a + pids(extra, 90000)
        rec = post(b, 4, f"XB_{a_len + extra}")
        print(f"[driver] ext B status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r2":
        # 120 tok prefilled (page0 of G0 at 128 stays partial) + 10 generated
        # tokens crosses the first 128-token compressed-page boundary.
        rec = post(pids(120, 30000), 10, "R2_130")
        print(f"[driver] r2 status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r2_control":
        # 128 tok prefilled in ONE step: page0 is already full when first scanned.
        rec = post(pids(128, 40000), 4, "R2C_132")
        print(f"[driver] r2c status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r3":
        # 380 prompt + 4 generated = 384 = exactly 3x128 (and 12x32).
        rec = post(pids(380, 50000), 4, "R3_384")
        print(f"[driver] r3 status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r3_control":
        # same 380 prompt + 5 generated: the 384 boundary is crossed, but the
        # last page is still scanned only while partial.  Auxiliary data point
        # (shows that merely extending max_tokens does NOT recover the page).
        rec = post(pids(380, 51000), 5, "R3C_385")
        print(f"[driver] r3c status={rec['http']} usage={usage_body(rec)}", flush=True)
    elif MODE == "r3_prefill":
        # 384-token prompt pre-filled in ONE chunk: page2 (tokens 256..383) is
        # already FULL before the first decode step, so that step's prepare sees
        # it hashable and persists it.  max_tokens must be >=2 so that at least
        # one decode prepare runs (with mt=1 the request finishes in the prefill
        # step and no prepare ever sees the page).  Positive control isolating
        # "completed at finish" (r3) from "completed before finish" (this case).
        rec = post(pids(384, 52000), 3, "R3P_387")
        print(f"[driver] r3p status={rec['http']} usage={usage_body(rec)}", flush=True)
    else:
        print(f"[driver] unknown MODE={MODE}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
