"""D-store-2: the block that becomes full in the finishing step is never stored.

Real order per step: build_connector_meta (store scan) happens at schedule
time, then the step executes and `kv_cache_manager.cache_blocks` stamps the
now-full block; `request_finished` then removes `_reqs_to_store[req]` in the
same update.  No scan ever runs with the last block hashed, so the final
fully-computed block never reaches the CPU pool (the code's own TODO
"flush on finish" describes this gap).

Geometry: G0 page = 32 * compress_ratio(4) = 128 tokens.
  P=380 prefill, one 4-token decode step -> computed=384 = 3 pages exactly.
  Prefix that a later identical prompt would reuse: tokens 0..383, i.e. 3
  pages.

Control: run one extra scan/submit step while the request is still live
("request finishes one step later").  That is the missing flush-on-finish;
2 -> 3 stored.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/results/regression/store_finish_last_block.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

from storedrv import StoreDriver  # noqa: E402

P, TOTAL = 380, 384
P_NEG, TOTAL_NEG = 379, 383   # same shape, ends one token before the page end


def run(tag: str, ratio_aware: bool, flush: bool, P=P, total=TOTAL):
    d = StoreDriver(num_gpu=4096, num_cpu=1024,
                    ratio_aware_gblock=ratio_aware)
    req = d.new_request(P)
    d.step(req, P)
    d.step(req, total - P, placeholders=0)   # last page fills in this step
    flushed = d.flush_scan(req) if flush else None
    d.finish(req)
    d.pump(timeout=30)
    led, _ = d.ledger_groups()
    expected = total // d.pages[0]
    return {
        "tag": tag,
        "expected_pages": expected,
        "observed_stored": led[0],
        "missing": expected - led[0],
        "flush_scan_blocks": flushed,
        "pending_events_after_pump": len(d.sched._store_event_to_blocks),
        "state_present_after_finish": bool(d.sched._reqs_to_store),
    }


def main():
    stock = run("stock", False, False)
    ctl_ratio = run("control_ratio", True, False)
    ctl_flush = run("control_flush", True, True)
    neg_shape = run("negative_shape_T383", True, False,
                    P=P_NEG, total=TOTAL_NEG)

    # Both stock paths lose the last page; the only control that recovers it
    # is an additional scan before request_finished.
    # Law: "when the request ends, every fully-computed page is in the pool."
    # A page-aligned end fails under both stock and the ratio control (so the
    # failure is not D-store-1); the flush control passes.  The same-shape
    # request ending 1 token earlier passes -> the law is discriminating.
    verdict = (stock["missing"] == 1 and ctl_ratio["missing"] == 1
               and ctl_flush["missing"] == 0
               and neg_shape["missing"] == 0)
    out = {
        "case": "store_finish_last_block",
        "defect": "D-store-2",
        "repro": {"prefill": P, "total_computed": TOTAL,
                  "last_block_page_end": TOTAL},
        "stock": stock,
        "control_ratio_aware": ctl_ratio,
        "control_flush_before_finish": ctl_flush,
        "negative_shape_one_token_before_page_end": neg_shape,
        "control_desc": "one extra build_connector_meta+submit step before "
                        "request_finished (the missing flush-on-finish)",
        "reachability": {
            "note": "any request whose last computed token completes a group "
                    "page loses exactly that page; prefill-only stop (max_tokens"
                    "=1 / immediate EOS) loses every page of the request"
        },
        "verdict": "CONFIRMED" if verdict else "UNRESOLVED",
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
