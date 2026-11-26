#!/usr/bin/env python3
"""Make enable_dsa_cp mock-configurable (TP=1 cannot use SP/DSA-CP)."""
P = "/root/c48_e2e_w3/scripts/start_common.sh"
lines = open(P, encoding="utf-8").read().splitlines(True)
changed = 0
for i, line in enumerate(lines):
    if "enable_dsa_cp" not in line:
        continue
    if "printf" not in line and "base=" not in line:
        continue
    indent = line[:len(line) - len(line.lstrip())]
    if line.lstrip().startswith("printf"):
        lines[i] = indent + ("printf '%s' '{\"enable_cpu_binding\": true, "
                             "\"enable_dsa_cp\": '\"${MOCK_DSA_CP_ENABLE:-true}\"', "
                             "\"enable_flashcomm1\": '\"${MOCK_FLASHCOMM1_ENABLE:-true}\"'}' \n")
    else:
        lines[i] = indent + ("p|P) base='\"enable_cpu_binding\": true, "
                             "\"enable_dsa_cp\": '\"${MOCK_DSA_CP_ENABLE:-true}\"', "
                             "\"enable_flashcomm1\": '\"${MOCK_FLASHCOMM1_ENABLE:-true}\" ;;\n")
    changed += 1
assert changed == 2, "expected 2 dsa_cp lines, changed=%d" % changed
open(P, "w", encoding="utf-8").write("".join(lines))
print("dsa_cp knobs inserted", changed)
