#!/usr/bin/env python3
"""Summarise an r57.jsonl (run locally on the copied log)."""
import json
import sys


def main(path):
    rows = []
    for ln in open(path):
        ln = ln.strip()
        if ln:
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("== kinds:", json.dumps(kinds, sort_keys=True))
    print("== preemptions:")
    for r in rows:
        if r["kind"] == "preempt":
            print("  ", r["t"], "req", r.get("req"), "tokens", r.get("num_tokens"))
    print("== launch_copy (first 12):")
    for r in [x for x in rows if x["kind"] == "launch_copy"][:12]:
        print("  t=%-8s store=%s idx=%s n_src=%s n_dst=%s list_len=%s" % (
            r["t"], r["is_store"], r["idx"], r["n_src"], r["n_dst"],
            r.get("events_list_len")))
    print("== builds with stores:")
    for r in rows:
        if r["kind"] == "build_meta" and r.get("n_store_gpu"):
            print("  t=%-8s event=%s n_store=%s need_flush=%s preempted=%s" % (
                r["t"], r.get("store_event"), r.get("n_store_gpu"),
                r.get("need_flush"), r.get("preempted")))
    print("== flush windows:")
    for r in rows:
        if r["kind"] == "flush_enter":
            infl = r.get("inflight_unregistered") or {}
            print("  t=%-8s seq=%s need_flush=%s registered_store=%s "
                  "hwm=%s unregistered_blocks=%s pending=%s" % (
                      r["t"], r.get("seq"), r.get("need_flush"),
                      r.get("registered_store"), r.get("store_hwm_pre"),
                      len(infl), r.get("pending")))
    print("== copies (first 12):")
    for r in [x for x in rows if x["kind"] == "copy_done"][:12]:
        print("  t=%-8s store=%s idx=%s delayed=%s dur=%s src_changed=%s "
              "cpu_pristine=%s cpu_launch=%s pre=%s launch=%s cpu=%s "
              "reused_src=%s marker=%s" % (
                  r["t"], r.get("is_store"), r.get("idx"), r.get("delayed"),
                  r.get("dur_s"), r.get("src_changed_during_dma"),
                  r.get("cpu_matches_pristine"), r.get("cpu_matches_launch"),
                  (r.get("digest_pre") or "")[:10],
                  (r.get("digest_launch") or "")[:10],
                  (r.get("digest_cpu_post") or "")[:10],
                  r.get("reused_src"), r.get("reused_dst_marker_frac")))
    print("== reallocation of in-flight blocks:")
    for r in rows:
        if r["kind"] == "gpu_block_realloc_inflight":
            print("  t=%-8s hit=%s refcnt=%s events=%s" % (
                r["t"], r.get("inflight_hit"), r.get("refcnt_hit"),
                r.get("inflight_events")))
    print("== store completions:")
    for r in rows:
        if r["kind"] == "process_store_event":
            print("  t=%-8s event=%s registered=%s abandoned=%s launched=%s "
                  "copy_done=%s since_preempt=%s" % (
                      r["t"], r.get("event"), r.get("registered"),
                      r.get("abandoned"), r.get("launched"),
                      r.get("copy_done"), r.get("since_last_preempt_s")))
    print("== prefix matches:")
    for r in rows:
        if r["kind"] == "prefix_match":
            print("  t=%-8s req=%s computed=%s res=%s n_tokens=%s" % (
                r["t"], r.get("req"), r.get("computed"), r.get("res"),
                r.get("num_tokens")))
    for r in rows:
        if r["kind"] in ("manager_reset", "reset_prefix_cache",
                         "unpin_on_launch", "mark_on_reuse",
                         "control_drain", "wait_preempt_flush",
                         "wait_preempt_flush_done", "plan", "plan_fallback",
                         "store_flag_seen", "probe_installed", "worker_init",
                         "bind_pool", "gpu_block_realloc_inflight"):
            print("==", r["kind"], {k: v for k, v in r.items()
                                    if k not in ("kind", "pid", "tid")})


if __name__ == "__main__":
    main(sys.argv[1])
