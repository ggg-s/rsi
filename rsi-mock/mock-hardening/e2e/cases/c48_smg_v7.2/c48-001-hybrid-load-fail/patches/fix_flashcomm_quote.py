#!/usr/bin/env python3
P = "/root/c48_e2e_w3/scripts/start_common.sh"
lines = open(P, encoding="utf-8").read().splitlines(True)
fixed = 0
for i, line in enumerate(lines):
    if "base=" in line and "MOCK_FLASHCOMM1_ENABLE" in line:
        indent = line[:len(line) - len(line.lstrip())]
        lines[i] = indent + ("p|P) base='\"enable_cpu_binding\": true, "
                             "\"enable_dsa_cp\": true, \"enable_flashcomm1\": '"
                             "\"${MOCK_FLASHCOMM1_ENABLE:-true}\" ;;\n")
        fixed += 1
assert fixed == 1, "expected 1 base= line, fixed=%d" % fixed
open(P, "w", encoding="utf-8").write("".join(lines))
print("fixed", fixed)
