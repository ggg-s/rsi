#!/bin/bash
# B-B2（#444）：256K 邻域逼真驱动器 —— C48-SMG 1:1 参数下逼近 MML=262144。
#
# ## 意图（50-50 头号三形态 2 / 50-52 §5 A 家族 T1 / 对抗点 15）
#   MML=262144 是 #18951 崩溃阈值；GLM 假权重 max_position_embeddings 已抬到 262144 ⟹
#   派生上限天然 ≥262144 ⟹ 不依赖逃生阀；RoPE 表绑 262144 ⟹ 256K 邻域安全。
#   判据 = 1) 超长 prompt（≫4096 预算、逼近 MML）真跑通（L1 功能 completion==max_tokens）
#          2) L8(L1) 越界零命中（合法输入下零 oob，替代"逼 arm"——GLM 无 compress_ratios
#             ⟹ 阈值=MML ⟹ 合法输入结构性不可 arm，判据口径=零越界心跳）
#          3) 回灌 coverage 看 PUSH→COVERED 翻转（迭代闭环）
#
# ## 方法
#   1）先跑 REPEAT=1200（≈25K token）做耗时探针（判 P 侧每 token 开销，估算全量窗口）；
#   2）再跑 REPEAT=12000（≈252K token，96% MML）真逼近；
#   3）两轮都落盘判据汇总 + coverage 轨迹。
#
# ## 用法（宿主侧）
#   bash scripts/run_b2_256k.sh [--probe|--full|--dry-run]
#     --probe REPEAT=1200  |  --full REPEAT=12000（默认先 probe 后 full）
#   env 可覆盖：MOCK_PROFILE_HUGE_REPEAT / MOCK_E2E_CURL_MAXTIME / REPEAT_FULL
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"
CONTAINER_OUT="/mock_910b/_b2_results"
HOST_199_OUT="/home/mock_910b/_b2_results"
LOCAL_OUT="${HERE}/../_b2_results"
# ★C48-SMG 1:1 spec（对齐 _glm_cv7_ppfix4.sh 全参数）：GLM + c48smg KV + PP4 22,20,20,16 + TP2
SPEC_BASE="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"
# 256K 逼近公共 env：超长 prompt + 放大 curl 超时（252K-token 慢响应不被 600s 切掉）
SPEC_HUGE="MOCK_PROFILE_HUGE_PROMPT=1,MOCK_E2E_CURL_MAXTIME=7200,VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=7200"
# ★取证用：保留容器 tmpdir（p/d/proxy 日志 + 账本）供 L5 判据对象核查；默认不设零变化。
[ "${MOCK_E2E_KEEP_TMPDIR:-0}" = "1" ] && SPEC_HUGE="${SPEC_HUGE},MOCK_E2E_KEEP_TMPDIR=1"

rdk() { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }
log() { echo "[B2] $*"; }
die() { echo "[B2][FAIL] $*" >&2; exit 1; }

# 容器侧 runner（复用 GLM 机制：<envs,> <out>，production 档）
install_runner() {
    local tmp="/tmp/_b2_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
ENVS="${1:?envs}"; OUT="${2:?out}"
# ★逗号切分（对齐 _bench_run_longcode.sh:29）：只在「逗号后跟 KEY=」处切分，
#   naive `//,/ ` 会把 MOCK_PP_LAYER_PARTITION=22,20,20,16 值内逗号炸成裸词 ⟹ env 127。
ENVS="$(printf '%s\n' "${ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/ \1/g')"
mkdir -p "$(dirname "${OUT}")"
cd /mock_910b || exit 99
env ${ENVS} bash scripts/e2e_acceptance.sh --profile production > "${OUT}" 2>&1
echo $? > "${OUT}.exit"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_b2_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

run_one() {
    local tag="$1" repeat="$2"
    local envs="${SPEC_BASE},${SPEC_HUGE},MOCK_PROFILE_HUGE_REPEAT=${repeat}"
    local craw="${CONTAINER_OUT}/${BASE_VER}__b2_${tag}.txt"
    local lraw="${LOCAL_OUT}/${BASE_VER}__b2_${tag}.txt"
    # 前置清理（对齐 GLM 机制：只清本 mock 形态进程）
    rdk bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
    log "→ ${tag}：REPEAT=${repeat}（production 档 + C48-SMG 1:1），env=${envs}"
    timeout 7200 \
        ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" \
        bash /mock_910b/_b2_run_one.sh "${envs}" "${craw}"
    local trc=$?
    [ "${trc}" = "124" ] && log "⚠ ${tag} 触发 7200s 超时"
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__b2_${tag}.txt"      "${lraw}"      || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__b2_${tag}.txt.exit" "${lraw}.exit" || true
    local rc; rc="$(cat "${lraw}.exit" 2>/dev/null | tail -n1)"; [ -n "${rc}" ] || rc="${trc}"
    log "← ${tag} exit=${rc}；输出 ${lraw}"
    # 判定汇总 + prompt_tokens 抽取
    awk '/判定汇总（逐项）/{p=1} p{print} /^====.*====$/{if(p>1)exit; p++}' "${lraw}" 2>/dev/null | head -30
    grep -o '"prompt_tokens":[0-9]*' "${lraw}" 2>/dev/null | tail -1 && log "(prompt_tokens 取自响应末行)"
}

# ---- 主流程 ----
DRY=0; MODE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --probe)   MODE=probe; shift ;;
        --full)    MODE=full;  shift ;;
        *) die "未知参数 $1" ;;
    esac
done

log "C48-SMG 1:1 → production 档逼近 MML=262144；GLM token 速率≈21.02/repeat（已实测）"
if [ "${DRY}" = "1" ]; then
    log "  计划 --probe：REPEAT=${MOCK_PROFILE_HUGE_REPEAT:-1200}（≈25K token）"
    log "  计划 --full ：REPEAT=${REPEAT_FULL:-12000}（≈252K token，96% MML）"
    exit 0
fi

install_runner
mkdir -p "${LOCAL_OUT}"

FAILED=0
case "${MODE}" in
    probe) run_one probe "${MOCK_PROFILE_HUGE_REPEAT:-1200}" || FAILED=1 ;;
    full)  run_one full  "${REPEAT_FULL:-12000}" || FAILED=1 ;;
    *)     run_one probe  "${MOCK_PROFILE_HUGE_REPEAT:-1200}" || FAILED=1
           run_one full   "${REPEAT_FULL:-12000}" || FAILED=1 ;;
esac
log "完成：本地结果 ${LOCAL_OUT}"
exit "${FAILED}"
