#!/bin/bash
# C2 mtp 形态启动失败取证（2026-10-23）：保留 tmpdir，直读 p/d 启动日志找 P 退出 traceback。
set -u
STAGE=/mock_910b/_c2_stage/mtp_probe
mkdir -p "${STAGE}"
bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1
export MOCK_SPEC_CONF_D='{"num_speculative_tokens":2,"method":"mtp"}'
export MOCK_E2E_KEEP_TMPDIR=1
cd /mock_910b
bash scripts/e2e_acceptance.sh --profile production > "${STAGE}/e2e.log" 2>&1
echo "E2E_RC=$?" > "${STAGE}/e2e_rc.txt"
# 归档 tmpdir（保留 p.log/d.log/proxy 日志等）
cp -r /tmp/mock_e2e.* "${STAGE}/tmpdir/" 2>/dev/null || true
ls -la "${STAGE}/tmpdir/" > "${STAGE}/tmpdir_list.txt" 2>&1
# P/D 就绪前启动进程的直接日志（若不在 tmpdir 则找全局）
ls -la /mock_910b/*.log /tmp/*p*.log /tmp/*d*.log 2>/dev/null >> "${STAGE}/tmpdir_list.txt"
echo "DONE" > "${STAGE}/run.done"
