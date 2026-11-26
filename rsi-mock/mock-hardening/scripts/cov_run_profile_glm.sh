#!/bin/bash
# GLM(glm52-w4a8c8) + C48-SMG 形态 × coverage 轨迹采集（循环C）。
# 复用 .coveragerc_v023（parallel + source=vllm_src/vllm + vllm_ascend_src/vllm_ascend）。
# 用法: bash /mock_910b/cov_run_profile_glm.sh <profile:regress|production>
set -u
PROFILE="${1:-regress}"
MOCK_ROOT="${MOCK_ROOT:-/mock_910b}"
# ★本脚本所在目录（基线资产 / 邻居脚本按此定位，不依赖固定挂载点）
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COV_ROOT=/tmp/v023_glm_cov
COV_CFG="${MOCK_ROOT}/.coveragerc_v023"
mkdir -p "${COV_ROOT}"
# risk 桶复用（#457）：同一 profile 多桶时用 RISK_RUN_TAG 隔离 RUN_DIR（默认=PROFILE 保持原行为）
RUN_TAG="${RISK_RUN_TAG:-${PROFILE}}"
RUN_DIR="${COV_ROOT}/${RUN_TAG}"
rm -rf "${RUN_DIR}"
mkdir -p "${RUN_DIR}"

echo "########## GLM PROFILE=${PROFILE} START $(date +%H:%M:%S) ##########"

# ---- cleanup residual mock-owned processes (TERM then KILL), clear stale shm ----
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f '/mock_910b/fake_weights' 2>/dev/null || true
pkill -TERM -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 3
pkill -KILL -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -KILL -f '/mock_910b/fake_weights' 2>/dev/null || true
pkill -KILL -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 2
rm -f /dev/shm/mock_kv_* 2>/dev/null || true
rm -f /dev/shm/mock_struct_decl_* 2>/dev/null || true
echo "[cleanup] shm mock_kv count = $(ls /dev/shm/ 2>/dev/null | grep -c mock_kv)"

# ---- coverage + 启动超时 ----
export COVERAGE_PROCESS_START="${COV_CFG}"
export COVERAGE_FILE="${RUN_DIR}/.coverage"
export MOCK_E2E_LAUNCH_TIMEOUT="${MOCK_E2E_LAUNCH_TIMEOUT:-3000}"

# ---- GLM gl52-w4a8c8 + C48-SMG 形状（对齐 docs/50-46 #419 / glm_official_spec）----
# 形状导出均"预设优先"（${X:-default}）：risk 桶 runner 可在调用前 preset 覆盖（如 DSV4 plain/layerwise 桶）
export MODEL_PATH="${MODEL_PATH:-/mock_910b/fake_weights/glm52-w4a8c8}"
export MOCK_SERVED_MODEL_NAME="${MOCK_SERVED_MODEL_NAME:-glm-5}"
export MOCK_REQ_MODEL="${MOCK_REQ_MODEL:-glm-5}"
export MOCK_TOOL_PARSER="${MOCK_TOOL_PARSER:-glm47}"
export MOCK_REASONING_PARSER="${MOCK_REASONING_PARSER:-glm45}"
export MOCK_KV_CONNECTOR="${MOCK_KV_CONNECTOR:-c48smg}"
export MOCK_TP_SIZE="${MOCK_TP_SIZE:-2}"
export MOCK_PP_SIZE="${MOCK_PP_SIZE:-4}"
export MOCK_PP_LAYER_PARTITION="${MOCK_PP_LAYER_PARTITION:-22,20,20,16}"
export MOCK_PP_NUM_LAYERS="${MOCK_PP_NUM_LAYERS:-78}"
export MOCK_FAST_WEIGHT_LOAD="${MOCK_FAST_WEIGHT_LOAD:-1}"

# risk 桶扩展（#457）：EXTRA_ENVS = 换行分隔 KEY=VAL，在固定形态之后 export 覆盖
#   （用换行而非逗号分隔，避免把值内含逗号的 MOCK_PP_LAYER_PARTITION/MOCK_SPEC_CONF_D 炸开）
if [ -n "${EXTRA_ENVS:-}" ]; then
  while IFS= read -r kv; do
    [ -z "$kv" ] && continue
    export "$kv"
  done <<< "${EXTRA_ENVS}"
fi

bash "${MOCK_ROOT}/scripts/e2e_acceptance.sh" --profile "${PROFILE}" \
  > "${RUN_DIR}/stdout.log" 2>&1
RC=$?
echo "[GLM-${PROFILE}] exit code = ${RC}"
echo "[GLM-${PROFILE}] data files = $(ls -1 "${RUN_DIR}"/.coverage.* 2>/dev/null | wc -l)"

# ---- merge parallel data -> cov.json ----
(
  cd "${RUN_DIR}" || exit 0
  COVERAGE_FILE="${RUN_DIR}/.coverage" python3 -m coverage combine 2>&1
  COVERAGE_FILE="${RUN_DIR}/.coverage" python3 -m coverage json -o "${RUN_DIR}/cov.json" 2>&1
  echo "cov.json exists: $(test -f "${RUN_DIR}/cov.json" && echo yes || echo no) size=$(wc -c < "${RUN_DIR}/cov.json" 2>/dev/null)"
  # 2026-10-21 [id:49azkr] 执行轨迹(分支)分析: branch=True 后提取"未执行分支弧"
  python3 "${MOCK_ROOT}/scripts/glm_cov_branch.py" \
    --json "${RUN_DIR}/cov.json" \
    --out "${RUN_DIR}/cov_branch.tsv" 2>&1 | tail -20
  echo "cov_branch.tsv exists: $(test -f "${RUN_DIR}/cov_branch.tsv" && echo yes || echo no) rows=$(wc -l < "${RUN_DIR}/cov_branch.tsv" 2>/dev/null)"
)

# ---- C1 覆盖哨兵门（#447，RUN_SENTINEL=1 时启用）：coverage 后锁高验证价值路径 ----
# 哨兵清单/检查器见 _c48smg_artifacts/sentinel/sentinel_lines.tsv + scripts/check_sentinel.py
if [ -n "${RUN_SENTINEL:-}" ]; then
  echo "[GLM-${PROFILE}] RUN_SENTINEL=1 → 跑覆盖哨兵"
  python3 "${MOCK_ROOT}/scripts/check_sentinel.py" \
    --cov "${RUN_DIR}/cov.json" \
    --sentinel "${SELF_DIR}/sentinel_lines.tsv" \
    2>&1 | tee -a "${RUN_DIR}/sentinel.log" | tail -30
  SENT_RC="${PIPESTATUS[0]}"
  echo "[GLM-${PROFILE}] sentinel exit = ${SENT_RC}"
  echo "SENT_RC=${SENT_RC}" > "${RUN_DIR}/sentinel_rc.txt"
else
  echo "[GLM-${PROFILE}] RUN_SENTINEL 未设 ⟹ 跳过覆盖哨兵（默认保持 cov 采集原行为）"
fi

# ---- teardown ----
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f '/mock_910b/fake_weights' 2>/dev/null || true
pkill -TERM -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 3
echo "########## GLM PROFILE=${PROFILE} END $(date +%H:%M:%S) ##########"
echo "RC=${RC}" > "${RUN_DIR}/rc.txt"
exit 0
