"""D-store-1: pages first observed partially filled are skipped forever.

Law: blocks fully computed (token progress / group span, ratio-aware) must
reach the CPU offload pool.  Stock code computes the store ready-window with
the raw block_size (missing compress_ratio), so a compressed-group GPU block
that is still partial at its first scan is counted into
`state.num_stored_blocks[g]` (the "unhashed => never hashable" branch) and is
never stored after it later becomes full.

Control: multiply the suspicious quantity (g_block_size) by the group's
compress ratio.  The remaining 1-block gap is D-store-2 (finish-step block),
which this case deliberately does not control for.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/results/regression/store_partial_skip.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

from storedrv import StoreDriver  # noqa: E402

P, TOTAL, DEC = 256, 1024, 4


def run(ratio_aware: bool):
    d = StoreDriver(num_gpu=4096, num_cpu=1024,
                    ratio_aware_gblock=ratio_aware)
    req = d.new_request(P)
    d.step(req, P)
    computed = P
    while computed < TOTAL:
        n = min(DEC, TOTAL - computed)
        computed += n
        d.step(req, n, placeholders=3 if computed < TOTAL else 0)
    d.finish(req)
    d.pump(timeout=30)
    led, _ = d.ledger_groups()
    observed = led[0]
    # D-store-1 law: pages that were already full when a later scan ran must
    # be stored.  The final step's tokens (DEC) are not covered by any scan.
    expected_d1 = (TOTAL - DEC) // d.pages[0]
    expected = TOTAL // d.pages[0]           # G0 span = 32 * 4 = 128 tokens
    return {
        "ratio_aware": ratio_aware,
        "expected_d1_pages": expected_d1,
        "expected_pages": expected,
        "observed_stored": observed,
        "missing": expected - observed,
        "ledger_total": sum(led),
        "cpu_free": d.cpu_stats()["free"],
        "pending_events": len(d.sched._store_event_to_blocks),
    }


def main():
    stock = run(False)
    control = run(True)
    verdict = (stock["observed_stored"] < stock["expected_d1_pages"]
               and control["observed_stored"] == control["expected_d1_pages"]
               and control["missing"] <= 1)
    out = {
        "case": "store_partial_skip",
        "defect": "D-store-1",
        "repro": {"P": P, "total": TOTAL, "decode_step": DEC,
                  "group_span": 128},
        "stock": stock,
        "control": control,
        "control_desc": "g_block_size = block_size * cp_world_size "
                        "* compress_ratio (one-line change; runtime patch)",
        "law_d1": "every page fully computed before the final step is stored",
        "reachability": {
            "decode_pages_lost_stock": stock["expected_d1_pages"]
            - stock["observed_stored"],
            "note": "in decode every compressed-group page is first observed "
                    "partially filled, so all of them are lost (stock stores "
                    "only pages that were already full at their first scan)"},
        "verdict": "CONFIRMED" if verdict else "UNRESOLVED",
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
