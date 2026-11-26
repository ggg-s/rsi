#!/usr/bin/env python3
"""C48-003 judge: parse probe JSONL -> predicate readings + verdict.

Usage: judge_003.py <probe.jsonl> [<out.json>]
"""
import json
import sys
import collections

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None

ev = []
for line in open(path):
    line = line.strip()
    if not line:
        continue
    try:
        ev.append(json.loads(line))
    except Exception:
        pass

by = collections.defaultdict(list)
for e in ev:
    by[e.get("ev")].append(e)

launches = {e["event_idx"]: e for e in by.get("launch", [])}
copy_start = {e["event_idx"]: e for e in by.get("copy_start", [])}
copy_end = {e["event_idx"]: e for e in by.get("copy_end", [])}

store_launch = {i: e for i, e in launches.items() if e.get("is_store")}
load_launch = {i: e for i, e in launches.items() if not e.get("is_store")}

flushes = []
fent = by.get("flush_enter", [])
fext = by.get("flush_exit", [])
for a, b in zip(fent, fext):
    flushes.append({
        "t_enter": a["t"], "t_exit": b["t"], "dur": b.get("dur"),
        "store_events_pub_at_enter": a.get("store_events_pub"),
        "in_flight_stores_at_enter": a.get("in_flight_stores"),
        "in_flight_stores_at_exit": b.get("in_flight_stores_at_exit"),
        "flush_returned_before_copy_done": b.get("flush_returned_before_copy_done"),
    })

# For each flush, which store copies were still in flight across the flush window?
# A store overlaps iff it was launched before flush_exit AND its copy had not yet
# finished by flush_exit (copy_end None or > flush_exit). "in progress during
# flush" additionally requires copy_start <= flush_enter.
overlaps = []
for f in flushes:
    te, tx = f["t_enter"], f["t_exit"]
    for i, e in store_launch.items():
        tl = e.get("t_launch")
        cs = copy_start.get(i)
        ce = copy_end.get(i)
        if tl is None or tl > tx:
            continue
        done_before_exit = (ce is not None and ce["t"] <= tx)
        if done_before_exit:
            continue
        overlaps.append({
            "event_idx": i,
            "launch": tl,
            "copy_start": cs["t"] if cs else None,
            "flush_enter": te,
            "flush_exit": tx,
            "copy_end": ce["t"] if ce else None,
            "published_at_flush_enter": i in (f.get("store_events_pub_at_enter") or []),
            "copy_in_progress_at_flush_enter": (cs is not None and tl <= te
                                                 and (ce is None or ce["t"] >= te)),
            "flush_returned_before_copy_done": True,
        })
for f in flushes:
    f["flush_returned_before_copy_done"] = any(
        o for o in overlaps if o["flush_enter"] == f["t_enter"])

# store digest integrity
store_integrity = []
for i, e in store_launch.items():
    ce = copy_end.get(i, {})
    d0 = e.get("src_digest_launch")
    d1 = ce.get("src_digest_copy")
    d2 = ce.get("src_digest_copy_end")
    ddst = ce.get("dst_digest")
    store_integrity.append({
        "event_idx": i, "src_digest_launch": d0, "src_digest_copy": d1,
        "src_digest_copy_end": d2, "dst_digest": ddst,
        "src_changed_launch_vs_copy": (d0 is not None and d1 is not None and d0 != d1),
        "dst_matches_src": (d1 is not None and ddst is not None and d1 == ddst),
    })

reuse = {
    "get_new_tracked": by.get("bp_get_new_tracked", []),
    "free_tracked": by.get("bp_free_blocks_tracked", []),
    "touch_tracked": by.get("bp_touch_tracked", []),
}

# Address-level L3 hazard: was a store-source block REALLOCATED (get_new_blocks)
# or freed-to-0 WHILE its own store copy was still in flight?
def _store_window(block_id):
    wins = []
    for i, e in store_launch.items():
        if block_id in (e.get("src") or []):
            cs = copy_start.get(i, {}).get("t")
            ce = copy_end.get(i, {}).get("t")
            wins.append((i, e.get("t_launch"), cs, ce))
    return wins

reuse_during_flight = []
for e in by.get("bp_get_new_tracked", []):
    for bid, ref in (e.get("blk") or []):
        for (i, tl, cs, ce) in _store_window(bid):
            if cs is None and ce is None:      # copy never ran
                continue
            # overlay test against [launch, copy_end]
            t = e["t"]
            end = ce if ce is not None else 1e18
            if (tl or 0) <= t <= end:
                reuse_during_flight.append({
                    "block": bid, "t_realloc": t, "event_idx": i,
                    "store_launch": tl, "copy_start": cs, "copy_end": ce,
                    "kind": "get_new_blocks"})
for e in by.get("bp_free_blocks_tracked", []):
    for bid, ref in (e.get("blk") or []):
        if ref != 0:
            continue
        for (i, tl, cs, ce) in _store_window(bid):
            end = ce if ce is not None else 1e18
            t = e["t"]
            if (tl or 0) <= t < end:
                reuse_during_flight.append({
                    "block": bid, "t_free0": t, "event_idx": i,
                    "store_launch": tl, "copy_start": cs, "copy_end": ce,
                    "kind": "free_to_0"})

reuse["during_flight"] = reuse_during_flight

summary = {
    "counts": {k: len(v) for k, v in by.items()},
    "store_scheduled": len(by.get("store_scheduled", [])),
    "n_store_launched": len(store_launch),
    "n_load_launched": len(load_launch),
    "n_flushes": len(flushes),
    "n_preempt_need_flush": sum(1 for e in by.get("preempt_enter", []) if e.get("need_flush")),
    "flushes": flushes,
    "flush_inflight_overlap": overlaps,
    "any_flush_returned_before_copy_done": any(f["flush_returned_before_copy_done"] for f in flushes),
    "store_integrity": store_integrity,
    "any_src_changed": any(s["src_changed_launch_vs_copy"] for s in store_integrity),
    "any_dst_mismatch": any(not s["dst_matches_src"] for s in store_integrity
                            if s["src_digest_copy"] and s["dst_digest"]),
    "tracked_block_reallocated": bool(reuse["get_new_tracked"]),
    "tracked_block_freed": bool(reuse["free_tracked"]),
    "reuse_during_store_flight": reuse_during_flight,
    "any_reuse_during_flight": bool(reuse_during_flight),
    "reuse_events": reuse,
    "register": by.get("register_kv_caches"),
}

# verdict
if summary["n_flushes"] == 0 or summary["n_store_launched"] == 0:
    verdict = "NOT_TRIGGERED"
elif summary["any_src_changed"] or summary["any_dst_mismatch"] or summary["any_reuse_during_flight"]:
    verdict = "L3"
elif summary["any_flush_returned_before_copy_done"]:
    verdict = "L2"
else:
    verdict = "L2_NO_WINDOW"
summary["verdict"] = verdict

txt = json.dumps(summary, indent=1, default=str)
print(txt)
if out:
    open(out, "w").write(txt)
