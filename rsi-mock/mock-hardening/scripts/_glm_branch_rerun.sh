#!/bin/bash
# 循环C branch 重跑#2（2026-10-21）：确证 UP-009 崩溃点。
# 目的：branch=True coverage 下 C48-SMG E2E 首跑 RC=1（L1/L2/L4 500）——
#   开 UP-009 探针哨兵 + 保留 tmpdir，确认崩溃栈是否 :2907 sync_and_slice。
# 只读探针；不改真源码。
set -u
touch /mock_910b/tmp/.pp_int_probe_on
rm -f /mock_910b/tmp/pp_int_dbg_*.log /mock_910b/tmp/pp_int_probe_err_*.log
export MOCK_E2E_KEEP_TMPDIR=1
bash /mock_910b/cov_run_profile_glm.sh regress 2>&1 | tail -60
