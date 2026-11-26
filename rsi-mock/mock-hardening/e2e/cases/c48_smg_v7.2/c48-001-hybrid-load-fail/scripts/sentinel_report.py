#!/usr/bin/env python3
"""Summarize C48-001 L3 sentinel_slot evidence for one case log dir."""
import json
import sys

logd = sys.argv[1]
p = logd.rstrip("/") + "/probe.jsonl"
ev = []
try:
    with open(p, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    ev.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
except OSError as exc:
    print("NO_PROBE", exc)
    sys.exit(0)

s = [e for e in ev if e.get("event") == "sentinel_slot"]
succ = [e for e in s if e.get("ret") == 0]
fail = [e for e in s if isinstance(e.get("ret"), int) and e.get("ret") < 0]


def inr(e):
    post = e.get("post") or {}
    return bool(post.get("in_range")) and (post.get("n") or 0) > 0


slot_read_ok = any(inr(e) for e in s)
succ_present_all = all(e.get("sentinel_present") for e in succ) if succ else None
fail_present_any = any(e.get("sentinel_present") for e in fail) if fail else None
g1f = [e for e in fail if e.get("group") == 1]
g1s = [e for e in succ if e.get("group") == 1]
g1s_present_all = all(e.get("sentinel_present") for e in g1s) if g1s else None
blk3465 = [e for e in s if 3465 in (e.get("block_ids") or [])]


def slim(e):
    return {
        "group": e.get("group"),
        "block_ids": e.get("block_ids"),
        "ret": e.get("ret"),
        "wrote": e.get("wrote"),
        "sentinel_present": e.get("sentinel_present"),
        "changed": e.get("changed"),
        "post_in_range": (e.get("post") or {}).get("in_range"),
        "post_n": (e.get("post") or {}).get("n"),
        "post_sample": (e.get("post") or {}).get("sample"),
        "pre_sample": (e.get("pre") or {}).get("sample"),
    }


summary = {
    "n_events": len(s),
    "n_success_keys": len(succ),
    "n_fail_keys": len(fail),
    "slot_read_ok": slot_read_ok,
    "success_sentinel_present_all": succ_present_all,
    "fail_sentinel_present_any": fail_present_any,
    "group1_fail_events": len(g1f),
    "group1_fail_block_ids": sorted({b for e in g1f for b in (e.get("block_ids") or [])}),
    "group1_success_events": len(g1s),
    "group1_success_sentinel_present_all": g1s_present_all,
    "events_with_block_3465": [slim(e) for e in blk3465],
    "sample_group1_fail": [slim(e) for e in g1f[:3]],
    "sample_group1_success": [slim(e) for e in g1s[:2]],
    "sample_any_success": [slim(e) for e in succ[:2]],
}
print(json.dumps(summary, ensure_ascii=False, indent=2))
with open(logd.rstrip("/") + "/sentinel_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)
