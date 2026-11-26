from __future__ import annotations
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))
from storedrv import StoreDriver

P, TOTAL, DEC = 256, 1024, 4


def run(two, ratio_aware):
    d = StoreDriver(num_gpu=4096, num_cpu=1024, ratio_aware_gblock=ratio_aware)
    owner = {}
    a = d.new_request(P, rid="A")
    b = d.new_request(P, rid="B") if two else None
    reqs = [a] + ([b] if two else [])
    for r in reqs:
        d.step(r, P)
        for grp in d._ids(r.request_id):
            for blk in grp:
                owner[int(blk)] = r.request_id
    counts = {r.request_id: P for r in reqs}
    subs = {r.request_id: 0 for r in reqs}
    traj = []
    while any(c < TOTAL for c in counts.values()):
        for r in reqs:
            c = counts[r.request_id]
            if c < TOTAL:
                n = min(DEC, TOTAL - c)
                counts[r.request_id] = c + n
                rec = d.step(r, n, placeholders=3 if c + n < TOTAL else 0)
                subs[r.request_id] += rec["meta_store_blocks"]
                for grp in d._ids(r.request_id):
                    for blk in grp:
                        owner[int(blk)] = r.request_id
                if rec["meta_store_blocks"]:
                    st = d.sched._reqs_to_store[r.request_id]
                    traj.append((r.request_id, rec["computed_after"],
                                 rec["meta_store_blocks"],
                                 list(st.num_stored_blocks)))
                step_idx = len(d.steps)
                if step_idx in (2, 3, 4, 5, 34, 35, 36, 37):
                    st = d.sched._reqs_to_store[r.request_id]
                    traj.append(("probe", r.request_id, step_idx,
                                 rec["computed_after"], rec["scan_store_blocks"],
                                 rec["meta_store_blocks"],
                                 list(st.num_stored_blocks)))
    d.finish(a)
    if two:
        d.finish(b)
    d.pump(timeout=60)
    per = {r.request_id: 0 for r in reqs}
    for gid, _g in d.store_ledger:
        o = owner.get(int(gid))
        if o in per:
            per[o] += 1
    led, _ = d.ledger_groups()
    return {"two": two, "ratio_aware": ratio_aware, "led_g0": led[0],
            "sub_blocks": subs, "per_req": per,
            "events": d.sched._store_event_counter - 1,
            "traj": traj[:40]}


out = {
    "single_ctl": run(False, True),
    "two_stock": run(True, False),
    "two_ctl": run(True, True),
}
print("=====RESULT=====")
print(json.dumps(out, indent=1, default=str))
