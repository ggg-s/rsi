#!/bin/bash
# GLM(glm52-w4a8c8) + C48-SMG × MTP 投机（P num1 / D num3，deepseek_mtp）E2E 真跑（循环B/#428）。
# 目的：验证 UP-004（zip 静默截断）/ CV7-MTP 豁免在 GLM/plain 形态下是否按预期走、有无截断/越界。
# 用法: bash /mock_910b/_glm_mtp_acceptance.sh <profile:regress>
set -u
PROFILE="${1:-regress}"
MOCK_ROOT=/mock_910b
OUT_DIR=/tmp/v023_glm_mtp
mkdir -p "${OUT_DIR}"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

echo "########## GLM MTP PROFILE=${PROFILE} START $(date +%H:%M:%S) ##########"

# ---- cleanup residual mock-owned processes, clear stale shm ----
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f '/mock_910b/fake_weights' 2>/dev/null || true
sleep 2
pkill -KILL -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -KILL -f '/mock_910b/fake_weights' 2>/dev/null || true
sleep 1
rm -f /dev/shm/mock_kv_* /dev/shm/mock_struct_decl_* 2>/dev/null || true

export MOCK_E2E_LAUNCH_TIMEOUT="${MOCK_E2E_LAUNCH_TIMEOUT:-3000}"
export MOCK_E2E_KEEP_TMPDIR=1

# ---- GLM C48-SMG 形状 ----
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
# ---- MTP 投机（生产 C48-SMG：P deepseek_mtp num1 + enforce_eager / D deepseek_mtp num3）----
# ★对照实验开关：#428 循环B —— `MOCK_SPEC_CONF_P_SET=0` 关闭 P 侧投机（定位 PP1 intermediate
#   0 行 crash 是否 P spec 触发）；默认 1 = 生产形态（1:1 对齐 C48-SMG P 侧 argv）。
P_SPEC_DEFAULT='{"num_speculative_tokens": 1, "method": "deepseek_mtp", "enforce_eager": true}'
if [ "${MOCK_SPEC_CONF_P_SET:-1}" = "1" ]; then
  export MOCK_SPEC_CONF_P="${MOCK_SPEC_CONF_P:-$P_SPEC_DEFAULT}"
else
  export MOCK_SPEC_CONF_P=""
fi
D_SPEC_DEFAULT='{"num_speculative_tokens": 3, "method": "deepseek_mtp"}'
if [ "${MOCK_SPEC_CONF_D_SET:-1}" = "1" ]; then
  export MOCK_SPEC_CONF_D="${MOCK_SPEC_CONF_D:-$D_SPEC_DEFAULT}"
else
  export MOCK_SPEC_CONF_D=""
fi
# #428：oob_l3 崩溃帧形状取证（llm_base_proposer._run_merged_draft），默认关零变化
export MOCK_OOB_L3_FRAME=1
# #428：PP 段间 intermediate 传输形状取证探针（只读诊断，默认关）
export MOCK_PP_INT_DEBUG=1

bash "${MOCK_ROOT}/scripts/e2e_acceptance.sh" --profile "${PROFILE}" \
  > "${OUT_DIR}/stdout.log" 2>&1
RC=$?
echo "[GLM-MTP-${PROFILE}] exit code = ${RC}"
echo "########## GLM MTP PROFILE=${PROFILE} END $(date +%H:%M:%S) ##########"
echo "RC=${RC}" > "${OUT_DIR}/rc.txt"
exit 0
