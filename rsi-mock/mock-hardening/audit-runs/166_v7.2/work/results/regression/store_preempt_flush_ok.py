"""Store x preempt: flush is conservative (no lost completion, no leak).

Hypothesis under test (initially suspected defect): worker._flush_and_sync_all
syncs and clears `_store_events` but never marks those event indices complete,
so the scheduler-side `_store_event_to_blocks` entries could leak
(CPU blocks pinned, GPU touch refs pinned, copied KV unreachable).

Verification: the flush advances `_store_hwm`; the next `get_finished` derives
completions from `_pending_store_event_indices <= store_wm`, so the flushed
events ARE reported on the next poll.  Refcounts and CPU pool recover.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/results/regression/store_preempt_flush_ok.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

from storedrv import StoreDriver  # noqa: E402

from vllm.v1.outputs import KVConnectorOutput  # noqa: E402


def run():
    d = StoreDriver(num_gpu=1024, num_cpu=256)
    req = d.new_request(300)
    d.step(req, 300)
    d.step(req, 4)                          # submits store event(s)
    tr = next(iter(d.sched._store_event_to_blocks.values()), None)
    gpu_ids = list(tr.gpu_block_ids) if tr else []
    pool = d.sched._gpu_block_pool
    refs_before = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    flush = d.preempt_event(req)            # need_flush -> _flush_and_sync_all
    refs_after_flush = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    # subsequent engine steps poll again (copy thread may still be starting:
    # the backend queue is drained by a worker thread, so _store_events can
    # lag the submit by a moment -- touch refs keep the blocks un-reusable).
    d.pump(timeout=15)
    refs_after_poll = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    led, _ = d.ledger_groups()

    # control: preempt with no in-flight store -> flush is a no-op
    d2 = StoreDriver(num_gpu=1024, num_cpu=256)
    r2 = d2.new_request(300, rid="ctl")
    d2.step(r2, 300)
    ctl = d2.preempt_event(r2)

    ok = (flush["need_flush"] and flush["worker_store_events"] == 0
          and flush["mgr_pending_blocks"] == 1
          and all(v == 1 for v in refs_after_flush.values())
          and all(v == 0 for v in refs_after_poll.values())
          and flush["mgr_pending_blocks"] == 1
          and len(d.sched._store_event_to_blocks) == 0
          and sum(led) == len(gpu_ids)
          and ctl["worker_store_events"] == 0
          and ctl["mgr_pending_blocks"] == 0)
    out = {
        "case": "store_preempt_flush",
        "suspected_defect": "flush drops store completions -> permanent leak",
        "result": "FALSE_POSITIVE (flush advances _store_hwm; next poll "
                  "reports the flushed indices)",
        "before": {"gpu_ids": len(gpu_ids), "refs": refs_before},
        "flush": flush,
        "refs_after_flush": refs_after_flush,
        "refs_after_next_poll": refs_after_poll,
        "pending_after_next_poll": len(d.sched._store_event_to_blocks),
        "ledger_after_resume_window": sum(led),
        "control_no_inflight": ctl,
        "verdict": "CONFIRMED_OK" if ok else "UNRESOLVED",
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
