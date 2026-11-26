#!/usr/bin/env python3
"""Let the mock emit enable_flashcomm1=false (needed only for the TP=1 E2E).

The C48-001 store-load branch is per-request and independent of TP/PP; running
TP=1 keeps the store in one process (no cross-process ledger races).  This is
a mock-side config knob, the image/source are untouched.
"""
P = "/root/c48_e2e_w3/scripts/start_common.sh"
src = open(P, encoding="utf-8").read()
if "MOCK_FLASHCOMM1_ENABLE" in src:
    print("flashcomm knob already present")
    raise SystemExit(0)

old1 = ("printf '%s' '{\"enable_cpu_binding\": true, \"enable_dsa_cp\": true, "
        "\"enable_flashcomm1\": true}'")
new1 = ("printf '%s' '{\"enable_cpu_binding\": true, \"enable_dsa_cp\": true, "
        "\"enable_flashcomm1\": '\"${MOCK_FLASHCOMM1_ENABLE:-true}\"'}'")
assert old1 in src, "printf flashcomm anchor missing"
src = src.replace(old1, new1, 1)

old2 = ("p|P) base='\"enable_cpu_binding\": true, \"enable_dsa_cp\": true, "
        "\"enable_flashcomm1\": true' ;;")
new2 = ("p|P) base='\"enable_cpu_binding\": true, \"enable_dsa_cp\": true, "
        "\"enable_flashcomm1\": '\"${MOCK_FLASHCOMM1_ENABLE:-true}\"' ;;")
assert old2 in src, "base flashcomm anchor missing"
src = src.replace(old2, new2, 1)

open(P, "w", encoding="utf-8").write(src)
print("flashcomm knob inserted")
