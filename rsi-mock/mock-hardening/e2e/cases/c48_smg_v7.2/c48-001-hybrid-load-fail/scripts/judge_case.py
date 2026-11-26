#!/usr/bin/env python3
"""Judge one C48-001 E2E case from logs.

Behaviour evidence (all cases): store-leaf failure -> _invalid_block_ids ->
scheduler recompute (single group) vs silent skip (multi group).

Content evidence (dsv4_multi / dsv4_control with MOCK_C48_SENTINEL=1): the
probe wraps the store leaf get(), emulates the real successful landing by
writing a sentinel pattern into exactly the KV slots a successful get would
fill, then reads the worker kv_caches tensors back.  A failed key (ret<0) must
show the sentinel ABSENT (slot keeps pre-load bytes) while a successful key
(ret==0) must show it PRESENT.  This is what upgrades the finding from L2
(behaviour: no recompute) to L3 (content: failed KV slot never loaded).
"""
import json
import os
import re
import sys

case = sys.argv[1]
logd = sys.argv[2]


def read(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return default


p = read(os.path.join(logd, "p.log"))
m = re.search(r"num_kv_cache_groups:\s*(\d+)", p)
groups = int(m.group(1)) if m else None
skip = "Skip invalid-block fallback" in p
recovered = "Recovered from KV load failure" in p
store_fail = "c48_store] fail-get" in p

probe = []
for line in read(os.path.join(logd, "probe.jsonl")).splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        probe.append(json.loads(line))
    except json.JSONDecodeError:
        pass


def events(name):
    return [e for e in probe if e.get("event") == name]


enters = [e for e in events("start_load_kv_enter") if e.get("reqs")]
enter = enters[-1] if enters else None

nonempty_exits = [e for e in events("start_load_kv_exit") if e.get("invalid_after")]
exit_ = nonempty_exits[-1] if nonempty_exits else (
    events("start_load_kv_exit")[-1] if events("start_load_kv_exit") else None)

modrecs = [e for e in events("record_failed_blocks_module") if e.get("failed")]
modrec = modrecs[-1] if modrecs else (
    events("record_failed_blocks_module")[-1]
    if events("record_failed_blocks_module") else None)

consumes = [e for e in events("get_block_ids_with_load_errors")
            if isinstance(e.get("ret"), list) and e["ret"]]
consume = consumes[-1] if consumes else (
    events("get_block_ids_with_load_errors")[-1]
    if events("get_block_ids_with_load_errors") else None)

group_lens = None
if enter and enter.get("reqs"):
    group_lens = [r.get("lens") for r in enter["reqs"]]
invalid_after = exit_.get("invalid_after") if exit_ else None
failed_blocks = modrec.get("failed") if modrec else None
consumed = consume.get("ret") if consume else None
if consumed == "set()" or consumed == []:
    consumed = []

req1 = {}
req2 = {}
for name, var in (("req1_seed.json", "req1"), ("req2_probe.json", "req2")):
    try:
        with open(os.path.join(logd, name), encoding="utf-8") as fh:
            val = json.load(fh)
    except (OSError, json.JSONDecodeError):
        val = {}
    if var == "req1":
        req1 = val
    else:
        req2 = val

# ---------------------------------------------------------------- content evidence
sents = events("sentinel_slot")


def _post(e):
    return e.get("post") or {}


def _in_range(e):
    return bool(_post(e).get("in_range"))


def _present(e):
    return bool(e.get("sentinel_present"))


success_keys = [e for e in sents if e.get("ret") == 0]
fail_keys = [e for e in sents
             if isinstance(e.get("ret"), int) and e.get("ret") < 0]
grp1_success = [e for e in success_keys if e.get("group") == 1]
grp1_fail = [e for e in fail_keys if e.get("group") == 1]

slot_read_ok = any(_in_range(e) and (_post(e).get("n") or 0) > 0 for e in sents)

success_present_all = (all(_present(e) for e in success_keys)
                       if success_keys else None)
grp1_success_present_all = (all(_present(e) for e in grp1_success)
                            if grp1_success else None)
fail_present_any = (any(_present(e) for e in fail_keys)
                    if fail_keys else None)
grp1_fail_present_any = (any(_present(e) for e in grp1_fail)
                         if grp1_fail else None)

grp1_fail_block_ids = sorted({b for e in grp1_fail for b in (e.get("block_ids") or [])})

# pick representative events for the report
def _slim(e):
    if e is None:
        return None
    return {
        "group": e.get("group"),
        "block_ids": e.get("block_ids"),
        "ret": e.get("ret"),
        "wrote": e.get("wrote"),
        "sentinel_present": e.get("sentinel_present"),
        "changed": e.get("changed"),
        "post": e.get("post"),
        "pre_sample": (e.get("pre") or {}).get("sample"),
    }


fail_sample = _slim(grp1_fail[0]) if grp1_fail else (_slim(fail_keys[0]) if fail_keys else None)
success_sample = (_slim(grp1_success[0]) if grp1_success
                 else (_slim(success_keys[0]) if success_keys else None))

content_evidence = {
    "sentinel_enabled": bool(sents),
    "slot_read_ok": slot_read_ok,
    "n_sentinel_events": len(sents),
    "n_success_keys": len(success_keys),
    "n_fail_keys": len(fail_keys),
    "success_sentinel_present_all": success_present_all,
    "group1_fail_block_ids": grp1_fail_block_ids,
    "group1_fail_sentinel_present": grp1_fail_present_any,
    "group1_success_sentinel_present_all": grp1_success_present_all,
    "fail_sentinel_present_any": fail_present_any,
    "sample_fail_key": fail_sample,
    "sample_success_key": success_sample,
}

# ---------------------------------------------------------------- verdict / level
# A load happened if the store leaf reported a failure OR the sentinel probe
# observed any get() landing (the control case has no failure by design).
load_attempted = bool(store_fail) or bool(sents)
verdict = "NOT_TRIGGERED"
reason = "no store get failure observed (load path not entered)"
level = "L2"
level_note = ""

if case == "glm_control":
    ok = (groups == 1 and bool(invalid_after) and bool(consumed) and recovered)
    verdict = "CONTROL_OK" if ok else "CONTROL_UNEXPECTED"
    reason = ("single-group branch recorded invalid blocks and scheduler recomputed"
              if ok else "single-group branch did not show expected invalid+recompute")
    level = "L2"
    level_note = "behaviour-only control (no sentinel on GLM)"
elif case == "dsv4_multi":
    ok = (load_attempted and groups is not None and groups >= 2 and skip
          and not invalid_after and not recovered)
    # content-level L3 requires: slot readable, failed group-1 key has NO
    # sentinel (never loaded), and successful keys DO have it (landing works).
    l3 = (slot_read_ok and grp1_fail_present_any is False
          and success_present_all is True)
    if ok:
        verdict = "CONFIRMED"
        reason = ("multi-group branch logged Skip invalid-block and left "
                  "_invalid_block_ids empty; no recompute")
    else:
        verdict = "NOT_CONFIRMED"
        reason = "multi-group branch did not match the defect signature"
    level = "L3" if l3 else "L2"
    if l3:
        level_note = ("failed group-1 KV slot never received the loaded sentinel "
                      "(never landed) while successful group slots did")
    else:
        level_note = "content-level sentinel evidence missing/incomplete; staying L2"
elif case == "dsv4_control":
    ok = (slot_read_ok and not fail_keys and len(success_keys) > 0
          and grp1_success_present_all is True)
    verdict = "CONTROL_OK" if ok else "CONTROL_UNEXPECTED"
    reason = ("successful get landed the sentinel into the group-1 KV slot "
              "(content-level positive control)" if ok
              else "group-1 success did not show sentinel in the KV slot")
    level = "L3-support" if ok else "L2"
    level_note = ("positive control for L3: same slot, success => sentinel present"
                  if ok else "positive control failed")
else:
    verdict = "UNKNOWN_CASE"

out = {
    "case": case,
    "groups": groups,
    "level": level,
    "level_note": level_note,
    "store_get_failed": store_fail,
    "load_attempted": load_attempted,
    "block_ids_by_group_lens": group_lens,
    "invalid_block_ids_after_start_load_kv": invalid_after,
    "record_failed_blocks_failed": failed_blocks,
    "get_block_ids_with_load_errors_ret": consumed,
    "skip_invalid_block_log": skip,
    "recompute_log": recovered,
    "req1_status": req1.get("status"),
    "req1_usage": req1.get("usage"),
    "req2_status": req2.get("status"),
    "req2_usage": req2.get("usage"),
    "req2_elapsed_s": req2.get("elapsed_s"),
    "content_evidence": content_evidence,
    "verdict": verdict,
    "reason": reason,
}
print(json.dumps(out, ensure_ascii=False, indent=2))
with open(os.path.join(logd, "verdict.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
sys.exit(0 if verdict in ("CONTROL_OK", "CONFIRMED") else 1)
