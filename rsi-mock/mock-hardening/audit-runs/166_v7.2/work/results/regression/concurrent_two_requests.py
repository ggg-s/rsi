"""Concurrency: do DEF-1 / D-store-1 / D-store-2 hold with 2 interleaved
requests sharing one scheduler, one worker and one event table?

Also checks the shared store event table for a "single wild pointer": every
store completion has a distinct sequential event index, the worker hwm
consumes them all, and no event is processed twice.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh \
     work/results/regression/concurrent_two_requests.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

from storedrv import StoreDriver  # noqa: E402
import loaddrv  # noqa: E402

P, TOTAL, DEC = 256, 1024, 4


def run_store_two(ratio_aware: bool, flush: bool):
    """Two requests interleaved A,B per decode step on one event table."""
    d = StoreDriver(num_gpu=4096, num_cpu=2048,
                    ratio_aware_gblock=ratio_aware)
    a = d.new_request(P, rid="A")
    b = d.new_request(P, rid="B")
    s = d.sched
    w = d.worker

    completed_g0 = {"A": 0, "B": 0}
    processed = []
    unattributed = 0
    orig_pe = s._process_store_event

    def pe(idx, _o=orig_pe):
        tr = s._store_event_to_blocks.get(idx)
        reqs = list(s._store_event_to_reqs.get(idx, ()))
        if tr:
            for gid in tr.gpu_block_ids:
                if d.id2group.get(int(gid)) == 0:
                    if reqs:
                        for r in reqs:
                            completed_g0[r] = completed_g0.get(r, 0) + 1
                    else:
                        nonlocal_unattributed()
        processed.append((int(idx), tuple(reqs),
                          len(tr.gpu_block_ids) if tr else 0))
        return _o(idx)

    def nonlocal_unattributed():
        nonlocal unattributed
        unattributed += 1

    s._process_store_event = pe

    d.step(a, P)
    d.step(b, P)
    ca = cb = P
    while ca < TOTAL or cb < TOTAL:
        for req, c in ((a, ca), (b, cb)):
            if c < TOTAL:
                n = min(DEC, TOTAL - c)
                d.step(req, n, placeholders=3 if c + n < TOTAL else 0)
        ca, cb = min(ca + DEC, TOTAL), min(cb + DEC, TOTAL)

    d.pump(timeout=60)                      # drain async completions, reqs live
    committed = {rid: int(s._reqs_to_store[rid].num_stored_blocks[0])
                 for rid in ("A", "B")}
    drained = dict(completed_g0)
    if flush:
        for req in (a, b):
            d.flush_scan(req, 1)
        d.pump(timeout=60)
    after_flush = dict(completed_g0)

    d.finish(a)
    d.finish(b)
    d.pump(timeout=60)

    span = d.pages[0]
    law_d1 = (TOTAL - DEC) // span
    law_finish = TOTAL // span
    ids = [x[0] for x in processed]
    return {
        "ratio_aware": ratio_aware,
        "flush_scan": flush,
        "span_g0": span,
        "law_d1_per_req": law_d1,
        "law_finish_per_req": law_finish,
        "committed_g0_per_req": committed,
        "completed_g0_per_req_after_drain": drained,
        "completed_g0_per_req_after_flush": after_flush,
        "completed_g0_per_req_final": dict(completed_g0),
        "completed_event_ids": ids,
        "unique_event_ids": len(set(ids)),
        "processed_events": len(processed),
        "unattributed_completions": unattributed,
        "event_counter": int(s._store_event_counter),
        "store_hwm": int(w._store_hwm),
        "events_left_worker": len(w._store_events),
        "events_left_sched": len(s._store_event_to_blocks),
        "event_table_consistent": (
            len(set(ids)) == len(ids)
            and len(w._store_events) == 0
            and len(s._store_event_to_blocks) == 0
            and w._store_hwm == s._store_event_counter - 1),
    }


def run_def1_two(ratio_aware: bool):
    """Two live requests, each with a compressed CPU prefix, same load table."""
    ctx = loaddrv.fresh(ratio_aware=ratio_aware, num_gpu=4096, num_cpu=8192)
    s = ctx["sched"]
    out = {"ratio_aware": ratio_aware, "requests": {}, "events": []}
    reqs = {}
    for rid in ("A", "B"):
        rec = {"alloc": None, "error": None, "ext": None, "pairs": None,
               "event": None, "completed": None}
        try:
            alloc = loaddrv.allocate(ctx, 4097, 4096, req_id=rid)
            rec["alloc"] = alloc.get("stage")
            rec["ext"] = alloc.get("ext")
            rec["gpu_pages"] = alloc.get("gpu_pages")
            reqs[rid] = alloc["req"]
        except Exception as exc:          # noqa: BLE001
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        out["requests"][rid] = rec
    if ratio_aware:
        # both requests are pending before the first meta: the real scheduler
        # merges them into ONE load event with a 2-request event->reqs map.
        cap = {}
        orig_bm = s.build_connector_meta

        def bm(so, _o=orig_bm):
            m = _o(so)
            # keep the first real event; drive() polls a second time with an
            # empty metadata after the transfer has been launched.
            if not cap and m.load_event is not None and m.load_event >= 0:
                cap["event"] = m.load_event
                cap["pairs"] = len(m.load_cpu_blocks or [])
                cap["reqs"] = {k: list(v) for k, v in
                               (m.load_event_to_reqs or {}).items()}
            return m

        s.build_connector_meta = bm
        fin, steps, _el, err = loaddrv.drive(ctx, req_id="A", timeout=60)
        if fin:
            loaddrv.complete(ctx, fin)
        ev = cap.get("event")
        pairs = cap.get("pairs", 0)
        mapped = cap.get("reqs", {}).get(ev, [])
        for rid in ("A", "B"):
            rec = out["requests"][rid]
            rec["event"] = int(ev) if ev is not None else None
            rec["pairs"] = int(pairs)
            rec["event_reqs"] = mapped
            rec["completed"] = bool(fin) and rid in mapped
        out["events"].append(ev)
        for rid in ("A", "B"):
            req = reqs.get(rid)
            if req is not None:
                s.request_finished_all_groups(req, [])
        ctx["gpu_mgr"].reset_prefix_cache()
        out["merged_event_covers_both"] = set(mapped) == {"A", "B"}
        out["control_pairs"] = int(pairs)
        out["control_drive_error"] = err
    out["stock_index_error"] = any(
        r["error"] and "IndexError" in r["error"] for r in out["requests"].values())
    out["both_requests_ready"] = all(
        (r["error"] is not None) if not ratio_aware else (r["alloc"] == "ready")
        for r in out["requests"].values())
    out["distinct_events"] = len(set(x for x in out["events"] if x is not None))
    return out


def main():
    stock = run_store_two(False, False)
    ctl = run_store_two(True, False)
    ctl_flush = run_store_two(True, True)

    total_committed_ctl = sum(ctl["committed_g0_per_req"].values())
    total_completed_ctl = sum(ctl["completed_g0_per_req_final"].values())
    total_completed_stock = sum(stock["completed_g0_per_req_final"].values())
    law_d1_total = 2 * stock["law_d1_per_req"]
    law_finish_total = 2 * stock["law_finish_per_req"]
    law_finish_flush_total = 2 * ctl_flush["law_finish_per_req"]

    d1_holds = (total_completed_stock < law_d1_total and
                total_completed_ctl == law_d1_total and
                total_committed_ctl == law_d1_total)
    d2_no_flush_missing = law_finish_total - total_completed_ctl
    d2_flush_missing = (law_finish_flush_total -
                        sum(ctl_flush["completed_g0_per_req_final"].values()))
    d2_present = d2_no_flush_missing == 2 and d2_flush_missing == 0
    table_ok = (stock["event_table_consistent"] and
                ctl["event_table_consistent"] and
                ctl_flush["event_table_consistent"] and
                stock["unique_event_ids"] == stock["processed_events"] and
                ctl["unique_event_ids"] == ctl["processed_events"])

    def1_stock = run_def1_two(False)
    def1_ctl = run_def1_two(True)
    def1_holds = (def1_stock["stock_index_error"] and
                  not def1_ctl["stock_index_error"] and
                  def1_ctl["both_requests_ready"] and
                  def1_ctl.get("merged_event_covers_both") is True and
                  def1_ctl.get("control_pairs", 0) > 0 and
                  def1_ctl.get("control_drive_error") is None)

    out = {
        "case": "concurrent_two_requests",
        "repro": {"requests": 2, "P": P, "total": TOTAL, "decode_step": DEC,
                  "interleave": "A,B per decode step on one scheduler/worker"},
        "D_store_1_stock": stock,
        "D_store_1_control": ctl,
        "D_store_2_control_flush": ctl_flush,
        "DEF_1_stock": def1_stock,
        "DEF_1_control": def1_ctl,
        "checks": {
            "DEF_1_holds_under_concurrency": def1_holds,
            "D_store_1_holds_under_concurrency": d1_holds,
            "D_store_2_present_under_concurrency": d2_present,
            "shared_event_table_consistent": table_ok,
        },
        "verdict": {
            "DEF_1": "CONFIRMED" if def1_holds else "REFUTED",
            "D_store_1": "CONFIRMED" if d1_holds else "REFUTED",
            "D_store_2": "CONFIRMED" if d2_present else "REFUTED",
            "single_wild_pointer": "REFUTED" if table_ok else "CONFIRMED",
        },
        "numbers": {
            "law_d1_total": law_d1_total,
            "stock_completed_total": total_completed_stock,
            "control_completed_total": total_completed_ctl,
            "control_committed_total": total_committed_ctl,
            "law_finish_total": law_finish_total,
            "control_no_flush_missing": d2_no_flush_missing,
            "control_flush_missing": d2_flush_missing,
        },
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1))
    sys.stdout.flush()
    ok = all(out["checks"].values()) and \
        out["verdict"]["single_wild_pointer"] == "REFUTED"
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
