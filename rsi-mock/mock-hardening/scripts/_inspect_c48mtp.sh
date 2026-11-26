#!/bin/bash
set -u
echo "--- runner 进程 ---"
ps -eo pid,etime,cmd 2>/dev/null | grep -E '_risk_trigger_one|cov_run_profile|e2e_acceptance|start_prefiller|start_decoder|start_proxy|vllm serve' | grep -v grep | head -12
echo "--- /tmp/risk_c48-mtp ---"
ls -la /tmp/risk_c48-mtp 2>&1 | head
echo "--- cov_stdout 尾 ---"
tail -12 /tmp/risk_c48-mtp/cov_stdout.log 2>&1
echo "--- STAGE ---"
ls -la /mock_910b/_c48smg_artifacts/risk/runs/c48-mtp 2>&1 | head
echo "--- shm ---"
ls /dev/shm/mock_kv_* 2>/dev/null | wc -l
echo DONE
