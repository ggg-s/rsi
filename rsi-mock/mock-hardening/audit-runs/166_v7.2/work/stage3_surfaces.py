"""Stage-3 sync surfaces + M38 call-order witness (store / finish / preempt)."""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from storedrv import StoreDriver, log  # noqa: E402

from vllm.v1.simple_kv_offload.metadata import (  # noqa: E402
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402


def witness_order():
    d = StoreDriver(num_gpu=1024, num_cpu=256)
    req = d.new_request(100)      # partial G0 page: fills at token 128
    d.step(req, 100)
    for _ in range(8):            # decode 4/step -> computed 132 at step 8
        d.step(req, 4)
    ev = d.witness.events
    first_stamp = next((i for i, e in enumerate(ev)
                        if e.startswith("cache_full_blocks")), None)
    window = ev[max(0, (first_stamp or 0) - 3):(first_stamp or 0) + 6]
    stamps = [(i, e) for i, e in enumerate(ev) if e.startswith("cache_full")]
    order_ok = False
    if len(stamps) >= 2:
        i, lab = stamps[-1]
        step = int(lab.split("@")[1].split("+")[0])
        before = any(e.startswith("worker.get_finished@%d" % step)
                     for e in ev[max(0, i - 6):i])
        after = any(e.startswith("prepare_store_specs@%d" % (step + 1))
                    for e in ev[i + 1:i + 4])
        order_ok = before and after
    return {"events_total": len(ev), "all": ev,
            "stamps": [e for _, e in stamps],
            "last_stamp_index": stamps[-1][0] if stamps else None,
            "order_ok_stamp_after_submit_before_next_scan": order_ok}


def finish_surface():
    d = StoreDriver(num_gpu=1024, num_cpu=256)
    req = d.new_request(300)
    d.step(req, 300)
    d.step(req, 4)                       # submits store event(s)
    pre = {"pending_events": len(d.sched._store_event_to_blocks),
           "worker_events": len(d.worker._store_events),
           "state": req.request_id in d.sched._reqs_to_store}
    d.finish(req)                        # finish with store in flight
    mid = {"pending_events": len(d.sched._store_event_to_blocks),
           "worker_events": len(d.worker._store_events),
           "state_present": req.request_id in d.sched._reqs_to_store,
           "state_finished": getattr(
               d.sched._reqs_to_store.get(req.request_id), "finished", None)}
    d.pump(timeout=20)
    post = {"pending_events": len(d.sched._store_event_to_blocks),
            "state_present": req.request_id in d.sched._reqs_to_store,
            "cpu": d.cpu_stats(), "ledger": d.ledger_groups()}
    return {"before_finish": pre, "after_finish_before_completion": mid,
            "after_completion": post,
            "verdict": "EXEC (deferred cleanup; completion releases refs)"
            if (mid["state_present"] and not mid["state_finished"] is False
                and not post["state_present"]) else "UNEXPLAINED"}


def preempt_surface():
    d = StoreDriver(num_gpu=1024, num_cpu=256)
    req = d.new_request(300)
    d.step(req, 300)
    d.step(req, 4)
    transfer = None
    for tr in d.sched._store_event_to_blocks.values():
        transfer = tr
        break
    gpu_ids = list(transfer.gpu_block_ids) if transfer else []
    pool = d.sched._gpu_block_pool
    refs_before = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    pre = d.preempt_event(req)
    refs_mid = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    # control: flush with no in-flight store -> no-op
    d2 = StoreDriver(num_gpu=1024, num_cpu=256)
    r2 = d2.new_request(300, rid="ctl")
    d2.step(r2, 300)
    ctl = d2.preempt_event(r2)
    # after the next get_finished the flushed events must be reported
    d.worker.clear_connector_metadata()
    d.worker.get_finished(set())
    wmeta = d.worker.build_connector_worker_meta()
    if wmeta is not None:
        d.sched.update_connector_output(KVConnectorOutput(
            kv_connector_worker_meta=wmeta))
    refs_after = {b: pool.blocks[b].ref_cnt for b in gpu_ids}
    post = {"pending_events": len(d.sched._store_event_to_blocks),
            "cpu": d.cpu_stats(), "ledger": d.ledger_groups(),
            "refs_after": refs_after}
    ok = (pre["worker_store_events"] == 0 and pre["mgr_pending_blocks"] == 1
          and post["pending_events"] == 0
          and all(v == 0 for v in refs_after.values())
          and sum(post["ledger"][0]) > 0)
    return {"before": {"gpu_ids": len(gpu_ids), "refs": refs_before},
            "flush": pre, "refs_after_flush": refs_mid,
            "control_no_inflight": ctl, "after_next_poll": post,
            "verdict": "EXEC (hwm advance => flushed events reported on next "
                       "poll; no leak)" if ok else "UNEXPLAINED"}


def main():
    out = {}
    try:
        out["witness"] = witness_order()
    except Exception as exc:  # noqa: BLE001
        out["witness"] = {"error": str(exc)}
    for name, fn in (("finish_surface", finish_surface),
                     ("preempt_surface", preempt_surface)):
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            out[name] = {"error": "%s: %s" % (type(exc).__name__, exc),
                         "tb": traceback.format_exc()[-1500:]}
    print("=====RESULT=====")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
