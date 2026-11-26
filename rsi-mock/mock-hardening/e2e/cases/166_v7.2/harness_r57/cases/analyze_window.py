#!/usr/bin/env python3
"""Extract the R5/R7 window observables from a probe/driver log pair.

Usage: python3 cases/analyze_window.py logs/<tag>.r57.jsonl logs/<tag>.driver.jsonl
"""
import json
import sys
from collections import Counter


def load(path):
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


def main():
    r57 = load(sys.argv[1])
    drv = load(sys.argv[2]) if len(sys.argv) > 2 else []
    kinds = Counter(r.get("kind") for r in r57)
    print("kinds:", dict(kinds))

    pre = [r for r in r57 if r.get("kind") == "preempt"]
    print(f"\npreemptions: {len(pre)}")
    for r in pre[:5]:
        print("  preempt", {k: r.get(k) for k in ("t", "req_id", "num_computed", "num_tokens")})

    fl = [r for r in r57 if r.get("kind") == "flush_enter"]
    print(f"\nflush_enter: {len(fl)}  (need_flush=true: "
          f"{sum(1 for r in fl if r.get('need_flush'))})")
    for r in fl:
        if r.get("need_flush"):
            print("  PREEMPT-FLUSH seq=%s t=%.2f registered_store=%s hwm_pre=%s "
                  "pending=%s inflight=%d"
                  % (r.get("seq"), r.get("t", 0), r.get("registered_store"),
                     r.get("store_hwm_pre"), r.get("pending"),
                     len(r.get("inflight_unregistered") or {})))
    print("  first/last routine flushes:")
    for r in (fl[:2] + fl[-2:]):
        print("   seq=%s t=%.2f registered_store=%s pending=%s inflight=%d need_flush=%s"
              % (r.get("seq"), r.get("t", 0), r.get("registered_store"),
                 r.get("pending"), len(r.get("inflight_unregistered") or {}),
                 r.get("need_flush")))

    la = [r for r in r57 if r.get("kind") == "launch_copy"]
    print(f"\nlaunch_copy: {len(la)}")
    for r in la[:3]:
        print("  launch", {k: r.get(k) for k in
                           ("t", "idx", "is_store", "n_src", "n_dst", "src_head",
                            "dst_head", "events_list_len")})

    cd = [r for r in r57 if r.get("kind") == "copy_done"]
    print(f"\ncopy_done: {len(cd)}")
    for r in cd[:4]:
        print("  copy_done", {k: r.get(k) for k in
                              ("t", "idx", "is_store", "n_src", "n_dst",
                               "src_changed_during_dma", "cpu_matches_launch",
                               "reused_src", "reused_dst_marker_frac",
                               "hold_s", "wait_s")})

    re_ = [r for r in r57 if r.get("kind") == "gpu_block_realloc_inflight"]
    print(f"\ngpu_block_realloc_inflight: {len(re_)}")
    for r in re_[:4]:
        print("  realloc", {k: r.get(k) for k in ("t", "block_id", "event_ids", "refcnt_hit")})

    ps = [r for r in r57 if r.get("kind") == "process_store_event"]
    print(f"\nprocess_store_event: {len(ps)}")
    for r in ps[:6]:
        print("  store_evt", {k: r.get(k) for k in
                              ("t", "event", "registered", "abandoned", "launched",
                               "copy_done", "since_last_preempt_s")})

    af = [r for r in r57 if r.get("kind") == "alloc_fail"]
    print(f"\nalloc_fail: {len(af)}")
    for r in af[:5]:
        print("  alloc_fail", {k: r.get(k) for k in
                               ("t", "req", "num_new_tokens", "pool_free", "pool_n")})

    bm = [r for r in r57 if r.get("kind") == "build_meta"]
    print(f"\nbuild_meta: {len(bm)}  with store: "
          f"{sum(1 for r in bm if (r.get('store_event') or -1) >= 0)}")
    for r in bm[:3]:
        print("  build", {k: r.get(k) for k in
                          ("t", "store_event", "n_store_gpu", "need_flush",
                           "preempted", "pool_free", "n_reqs_sched")})

    print(f"\ndriver records: {len(drv)}")
    done = [r for r in drv if r.get("kind") == "req_done"]
    if done:
        print("  req_done codes:", Counter(r.get("code") for r in done))
        print("  elapsed_s min/max: %.1f / %.1f"
              % (min(r.get("elapsed_s", 0) for r in done),
                 max(r.get("elapsed_s", 0) for r in done)))
    me = [r for r in drv if r.get("kind") == "metrics"]
    if me:
        print("  metrics:", {k: v for k, v in me[-1].items() if k != "t"})


if __name__ == "__main__":
    main()
