#!/usr/bin/env python3
"""Print a compact view of /work/logs/probe.jsonl (works on the 166 host)."""
import collections
import json
import os
import sys

_DEF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "logs", "probe.jsonl")
path = sys.argv[1] if len(sys.argv) > 1 else _DEF
last_n = int(sys.argv[2]) if len(sys.argv) > 2 else 8

evs = []
with open(path, encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            evs.append(json.loads(line))

preps = [e for e in evs if e.get("evt") == "prep"]
print(f"events={len(evs)} preps={len(preps)}")
seen = set()
for e in evs[-last_n:]:
    print("--", e.get("evt"), {k: e.get(k) for k in ("pid", "req", "num_ext", "groups", "hit") if k in e})
    if e.get("evt") == "prep":
        for rid, r in e["reqs"].items():
            print("   ", rid, "new=", r["num_new"], "confirmed=", r["confirmed"], "aligned=", r["aligned"])
            for g in r["groups"]:
                print("      g", g["g"], "ratio", g.get("ratio"), "eff", g.get("eff"),
                      "already", g["already"], "ready", g["ready"], "ids", g["n_ids"],
                      "scanned", g["scanned"], "null", g["not_hashable"],
                      "new_store", g.get("new_store"), "late_skip", g.get("late_hashable_skipped"),
                      "exp_full", g.get("exp_full"))

store = collections.Counter()
late = collections.Counter()
for e in preps:
    for rid, r in e["reqs"].items():
        for g in r["groups"]:
            store[(rid, g["g"])] += int(g.get("new_store", 0))
            late[(rid, g["g"])] += int(g.get("late_hashable_skipped", 0))
print("=== cumulative new_store / late_hashable_skipped ===")
for k in sorted(store):
    print("\t", k, "new_store=", store[k], "late_skip=", late[k])

print("=== flch (per-group prefix hit; tag cpu=offload pool, gpu=main pool) ===")
for e in evs:
    if e.get("evt") == "flch":
        print("\t tag=", e.get("tag"), "n_hashes=", e.get("n_hashes"),
              "max_hit=", e.get("max_hit"), "hit_len=", e.get("hit_len"))
        for p in e.get("per", []):
            print("\t   g", p.get("g"), p.get("spec"), "bs", p.get("bs"),
                  "cr", p.get("cr"), "blocks", p.get("blocks"), "hit", p.get("hit"))
for e in evs:
    if e.get("evt") in ("cpu_hit_patch_error", "flch_error",
                        "cpu_hit_patch_installed"):
        print("\t", e)

print("=== request_finished ===")
for e in evs:
    if e.get("evt") == "request_finished":
        print("\t", e)
print("=== store_complete (actual copied blocks) ===")
for e in evs:
    if e.get("evt") == "store_complete":
        print("\t", e)
print("=== errors ===")
for e in evs:
    if e.get("evt", "").endswith("_error"):
        print("\t", e)
