#!/bin/bash
set -u
echo "=== 相关进程 ==="
ps -eo pid,etime,rss,cmd 2>/dev/null | grep -E 'vllm serve|cov_run_profile|e2e_acceptance|_risk_trigger' | grep -v grep | awk '{print $1, $2, $3, $8, $9, $10}'
echo "=== tmp work ==="
ls -la /tmp/risk_c48-mtp/ 2>/dev/null
echo "=== RUN_DIR ==="
ls -la /tmp/v023_glm_cov/c48-mtp/ 2>/dev/null | head -20
echo "=== mock_e2e tmpdirs ==="
ls -dt /tmp/mock_e2e.* 2>/dev/null | head -3
echo DONE
