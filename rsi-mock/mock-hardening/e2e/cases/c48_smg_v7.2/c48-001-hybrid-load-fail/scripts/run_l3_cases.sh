#!/bin/bash
# Detached runner for the L3 sentinel round: two DSV4 cases (trigger + control).
# Backs up the previous behaviour-only dsv4_multi logs so the probe.jsonl is
# fresh (sentinel on) for this round.
set -uo pipefail
cd /root/c48_e2e_w3 || exit 1
rm -f run_l3.done
[ -d logs/dsv4_multi ] && mv logs/dsv4_multi "logs/dsv4_multi_r16_behavior_$(date +%s)"
rm -rf logs/dsv4_control
CASES="dsv4_multi dsv4_control" bash run_e2e.sh > run_l3.log 2>&1
echo "EXIT=$?" > run_l3.done
