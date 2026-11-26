#!/usr/bin/env python3
"""Summarize probe.jsonl + case_*.jsonl into per-request ledger facts."""

from __future__ import annotations

import collections
import json
import os
import sys

BLOCK = int(os.environ.get("BLOCK_SIZE", "32"))
PROBE = os.environ.get("PROBE_LOG", "/work/logs/probe.jsonl")
LOGDIR = os.environ.get("LOGDIR", "/work/logs")


def load(path):
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:  # noqa: BLE001
                        pass
    except FileNotFoundError:
        pass
    return out


def main() -> int:
    probe = load(PROBE)
    store = collections.Counter()
    late = collections.Counter()
    ratio = {}
    prep_steps = collections.Counter()
    errors = []
    hits = []
    for e in probe:
        evt = e.get("evt")
        if evt == "prep":
            for rid, r in (e.get("reqs") or {}).items():
                prep_steps[rid] += 1
                for g in r.get("groups", []):
                    key = (rid, g["g"])
                    store[key] += int(g.get("new_store", 0))
                    late[key] += int(g.get("late_hashable_skipped", 0))
                    ratio[g["g"]] = (g.get("gbs"), g.get("ratio"), g.get("eff"))
        elif evt == "gnmt":
            hits.append({k: e.get(k) for k in ("req", "num_tokens", "n_computed", "hit")})
        elif evt in ("usa_error", "gnmt_error"):
            errors.append({k: e.get(k) for k in ("evt", "req", "num_ext", "groups", "err")})
        elif evt == "request_finished":
            pass

    finished = {}
    actual_stored = collections.Counter()
    for e in probe:
        if e.get("evt") == "request_finished":
            finished[e.get("req")] = e
        elif e.get("evt") == "store_complete":
            for rid in e.get("reqs") or []:
                actual_stored[rid] += max(int(e.get("n_blocks", 0)), 0)

    cases = {}
    for name in sorted(os.listdir(LOGDIR)):
        if name.startswith("case_") and name.endswith(".jsonl"):
            mode = name[len("case_"):-len(".jsonl")]
            recs = load(os.path.join(LOGDIR, name))
            cases[mode] = [{"tag": r.get("tag"), "http": r.get("http"),
                            "prompt_len": r.get("prompt_len"), "max_tokens": r.get("max_tokens"),
                            "usage": _usage(r)} for r in recs]

    print("=== HTTP case results ===")
    for mode, recs in cases.items():
        print(f"[{mode}]")
        for r in recs:
            print(f"  {r['tag']:<12} http={r['http']} prompt={r['prompt_len']} "
                  f"max_tokens={r['max_tokens']} usage={r['usage']}")

    print("=== scheduler-side ledger (finished requests) ===")
    for rid, ev in finished.items():
        confirmed = ev.get("confirmed") or 0
        aligned = confirmed // BLOCK * BLOCK
        print(f"req={rid} finished confirmed={confirmed} aligned={aligned}")
        print("  stored_counter_at_finish=", ev.get("stored"),
              "actual_blocks_stored_total=", actual_stored.get(rid, 0))
        for g, (gbs, ra, eff) in sorted(ratio.items()):
            exp = aligned // (eff or BLOCK)
            print(f"  g{g}: eff={eff} ratio={ra} expected_full_pages={exp} "
                  f"actual_new_store={store.get((rid, g), 0)} "
                  f"late_hashable_skipped={late.get((rid, g), 0)}")

    print("=== CPU-hit lookups (get_num_new_matched_tokens) ===")
    for h in hits:
        print(" ", h)
    print("=== load-path errors (R1) ===")
    if not errors:
        print("  none")
    for x in errors:
        print(" ", x)

    if hits or errors:
        print("=== verdict hints ===")
        print("  r1_cpu_hit:", any((h.get("hit") or 0) > 0 for h in hits))
        print("  r1_index_error:", any("IndexError" in (x.get("err") or "") for x in errors))
    return 0


def _usage(rec):
    try:
        return json.loads(rec.get("body") or "{}").get("usage")
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
