#!/bin/bash
# C2 mtp 形态启动失败取证 v2（2026-10-23）：全量 C48-SMG env（对齐 cov_run_profile_glm.sh）+ MTP + KEEP。
set -u
STAGE=/mock_910b/_c2_stage/mtp_probe2
mkdir -p "${STAGE}"
bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1
# ---- C48-SMG 形态（对齐 cov_run_profile_glm.sh）----
export MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8
export MOCK_SERVED_MODEL_NAME=glm-5
export MOCK_REQ_MODEL=glm-5
export MOCK_TOOL_PARSER=glm47
export MOCK_REASONING_PARSER=glm45
export MOCK_KV_CONNECTOR=c48smg
export MOCK_TP_SIZE=2
export MOCK_PP_SIZE=4
export MOCK_PP_LAYER_PARTITION=22,20,20,16
export MOCK_PP_NUM_LAYERS=78
export MOCK_FAST_WEIGHT_LOAD=1
# ---- MTP 投机（D 侧，B4-05/C2 --mtp 同构）----
export MOCK_SPEC_CONF_D='{"num_speculative_tokens":2,"method":"mtp"}'
export MOCK_E2E_KEEP_TMPDIR=1
cd /mock_910b
bash scripts/e2e_acceptance.sh --profile production > "${STAGE}/e2e.log" 2>&1
echo "E2E_RC=$?" > "${STAGE}/e2e_rc.txt"
TMPD=$(ls -dt /tmp/mock_e2e.* 2>/dev/null | head -1)
[ -n "${TMPD}" ] && cp -r "${TMPD}" "${STAGE}/latest_tmpdir"
echo "DONE" > "${STAGE}/run.done"
