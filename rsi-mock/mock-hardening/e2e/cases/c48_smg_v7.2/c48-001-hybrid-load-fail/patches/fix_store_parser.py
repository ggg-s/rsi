#!/usr/bin/env python3
P = "/root/c48_e2e_w3/mock_packages/mock_mooncake/store.py"
s = open(P, encoding="utf-8").read()
assert "_c48_should_fail" in s, "store patch missing"
if '("none", "off")' in s:
    print("parser already fixed")
else:
    old = 'raw.lower() in ("0", "none", "off")'
    new = 'raw.lower() in ("none", "off")'
    assert old in s, "parser anchor missing"
    s = s.replace(old, new, 1)
    open(P, "w", encoding="utf-8").write(s)
    print("parser fixed")
# quick self-check
import importlib.util
spec = importlib.util.spec_from_file_location("c48_store_check", P)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("groups for '0' ->", sorted(mod._c48_parse_groups()) if hasattr(mod, "_c48_parse_groups") else "n/a")
