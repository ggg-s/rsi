#!/usr/bin/env python3
"""Add MOCK_C48_STORE_FORCE_EXIST_GROUPS (metadata-only store hit).

For DSV4 the AscendStore save keys are generated per cache-family granularity
(group 0 -> 128 tokens) while the lookup query keys use grouped_block_size
(32).  The store therefore reports a miss even though group 0 data exists.
This knob makes batch_is_exist report group 0 as present, i.e. the store
metadata says "hit" while the data-plane get still returns -1 for the missing
group 1 blocks.  That is exactly the C48-001 entry condition.
"""
P = "/root/c48_e2e_w3/mock_packages/mock_mooncake/store.py"
s = open(P, encoding="utf-8").read()
if "_c48_should_force_exist" in s:
    print("force-exist already present")
    raise SystemExit(0)

anchor = "def _c48_report(keys, failed):"
assert anchor in s, "report anchor missing"
helper = '''def _c48_should_force_exist(key):
    raw = _c48_os.environ.get("MOCK_C48_STORE_FORCE_EXIST_GROUPS", "").strip()
    if not raw or raw.lower() in ("none", "off"):
        return False
    if raw.lower() == "all":
        return True
    g = _c48_group_of(key)
    return g is not None and str(g) in {x.strip() for x in raw.replace(";", ",").split(",")}


'''
s = s.replace(anchor, helper + anchor, 1)

old = "        return [1 if k in self._store_ref else 0 for k in keys]"
new = "        return [1 if (_c48_should_force_exist(k) or k in self._store_ref) else 0 for k in keys]"
assert old in s, "batch_is_exist anchor missing"
s = s.replace(old, new, 1)

old2 = "        return 1 if key in self._store_ref else 0"
new2 = "        return 1 if (_c48_should_force_exist(key) or key in self._store_ref) else 0"
assert old2 in s, "is_exist anchor missing"
s = s.replace(old2, new2, 1)

open(P, "w", encoding="utf-8").write(s)
print("force-exist inserted")
