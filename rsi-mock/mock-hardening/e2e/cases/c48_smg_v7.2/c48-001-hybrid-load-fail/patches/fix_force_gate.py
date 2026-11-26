#!/usr/bin/env python3
"""Gate the forced-exists metadata behind a file so only the probe request
sees the fake hit (the seed stays a real prefill+save)."""
P = "/root/c48_e2e_w3/mock_packages/mock_mooncake/store.py"
s = open(P, encoding="utf-8").read()
if "MOCK_C48_FORCE_EXIST_FILE" in s:
    print("gate already present")
    raise SystemExit(0)
old = '''def _c48_should_force_exist(key):
    raw = _c48_os.environ.get("MOCK_C48_STORE_FORCE_EXIST_GROUPS", "").strip()
    if not raw or raw.lower() in ("none", "off"):
        return False
'''
new = '''def _c48_should_force_exist(key):
    raw = _c48_os.environ.get("MOCK_C48_STORE_FORCE_EXIST_GROUPS", "").strip()
    if not raw or raw.lower() in ("none", "off"):
        return False
    gate = _c48_os.environ.get("MOCK_C48_FORCE_EXIST_FILE", "")
    if gate and not _c48_os.path.exists(gate):
        return False
'''
assert old in s, "force helper anchor missing"
s = s.replace(old, new, 1)
open(P, "w", encoding="utf-8").write(s)
print("gate inserted")
