#!/usr/bin/env python3
"""Print per-group key counts from the mock store cross-process ledger.

Exit 0 only when every expected group has at least one key (arg 2).
"""
import json
import re
import sys

path = sys.argv[1]
expected = int(sys.argv[2]) if len(sys.argv) > 2 else 0
try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:  # noqa: BLE001
    print(json.dumps({"path": path, "error": repr(exc), "groups": {}}))
    sys.exit(1)

groups = {}
for key in data:
    m = re.search(r"@group:(\d+)@", str(key))
    g = int(m.group(1)) if m else -1
    groups[g] = groups.get(g, 0) + 1
print(json.dumps({"path": path, "total": len(data), "groups": groups}))
sys.exit(0 if len(groups) >= max(expected, 1) else 1)
