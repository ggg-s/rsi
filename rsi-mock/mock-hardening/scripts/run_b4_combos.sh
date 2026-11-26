#!/bin/bash
# B-B4（#446）：组合敏感对矩阵驱动器 —— C48-SMG 1:1 参数 × 现实配置组合的 E2E 逼真。
#
# ## 意图（50-50 批次 B 最后一环 / 组合几何 + 配置组合）
#   批次 B 前面的 B1（静态扫雷）/B2（256K 邻域）/B3（store/load 失败显式化）已收敛；
#   B4 逼"组合敏感对"：把集群/真实 GLM C48-SMG 配置里存在、但 mock C48-SMG 形态
#   当前未覆盖的组合开关逐一叠加到 1:1 基线上跑 production 档，看组合形态是否挖出新缺陷。
#
# ## 组合矩阵（叠加在 SPEC_BASE=C48-SMG 1:1 上，production 档 REPEAT=400≈8401 token）
#   B4-01 DP2×chunked        ：MOCK_DP_SIZE=2（DP⟹KV dp_size 联动，#386 域；C48-SMG KV 形态未跑过 DP）
#   B4-02 batched64×长prompt ：MOCK_MAX_NUM_BATCHED_TOKENS=64（集群真实 batched 64 附近；
#                              低预算⟹chunked 多步⟹slot-mapping/几何反复走）
#   B4-03 SFA×sparse        ：MOCK_ADDITIONAL_CONFIG_EXTRA='{"enable_sparse_sfa_c8":true,"li_c8":true}'
#                              （集群 GLM 真实 SFA 路径；L3 元素级取址层可能变可达，L8c 判据域）
#   B4-04 连接器对照         ：MOCK_KV_CONNECTOR=plain（c48smg 内层=MooncakeConnectorV1 plain；组合对照）
#   B4-05 MTP×PP4           ：MOCK_SPEC_CONF_D='{"num_speculative_tokens":2,"method":"mtp"}'
#                              （集群 P1/D3 投机或 PP；GLM C48-SMG PP4 下投机未跑过；CV7-MTP 豁免域）
#   B4-06 FULL_DECODE_ONLY×seqs4：MOCK_COMPILATION_CONFIG_JSON='{"mode":"FULL_DECODE_ONLY"}' +
#                                  MOCK_MAX_NUM_SEQS=4（编译带宽压缩 × 高并发序列）
#
# ## 用法（宿主侧）
#   bash scripts/run_b4_combos.sh [--only B4-0N] [--dry-run]
#   每个组合：production 档 E2E → _b4_results/<tag>.txt + .exit；全组合 exit 0 则零 FAIL。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"
CONTAINER_OUT="/mock_910b/_b4_results"
HOST_199_OUT="/home/mock_910b/_b4_results"
LOCAL_OUT="${HERE}/../_b4_results"

# ★C48-SMG 1:1 spec（与 run_b2_256k.sh 完全一致）
SPEC_BASE="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"

# ★取证用：保留容器 tmpdir（p/d/proxy 日志 + 账本）供启动失败下钻；默认不设零变化。
[ "${MOCK_E2E_KEEP_TMPDIR:-0}" = "1" ] && SPEC_BASE="${SPEC_BASE},MOCK_E2E_KEEP_TMPDIR=1"
log() { echo "[B4] $*"; }
die() { echo "[B4][FAIL] $*" >&2; exit 1; }

ALL_COMBOS="B4-01 B4-02 B4-03 B4-04 B4-05 B4-06"

combo_envs() {
    case "$1" in
        B4-01) echo 'MOCK_DP_SIZE=2' ;;
        B4-02) echo 'MOCK_MAX_NUM_BATCHED_TOKENS=64' ;;
        B4-03) echo "MOCK_ADDITIONAL_CONFIG_EXTRA='{\"enable_sparse_sfa_c8\":true,\"li_c8\":true}'" ;;
        B4-04) echo 'MOCK_KV_CONNECTOR=plain' ;;
        B4-05) echo "MOCK_SPEC_CONF_D='{\"num_speculative_tokens\":2,\"method\":\"mtp\"}'" ;;
        B4-06) echo "MOCK_COMPILATION_CONFIG_JSON='{\"mode\":\"FULL_DECODE_ONLY\"}',MOCK_MAX_NUM_SEQS=4" ;;
        *) return 1 ;;
    esac
}
combo_desc() {
    case "$1" in
        B4-01) echo "DP2×chunked" ;;
        B4-02) echo "batched64×长prompt" ;;
        B4-03) echo "SFA×sparse" ;;
        B4-04) echo "plain连接器对照" ;;
        B4-05) echo "MTP×PP4" ;;
        B4-06) echo "FULL_DECODE_ONLY×seqs4" ;;
        *) echo "?" ;;
    esac
}

install_runner() {
    local tmp="/tmp/_b4_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
ENVS="${1:?envs}"; OUT="${2:?out}"
# ★2026-10-22 第四坑（B4-03/05/06 三轮全挂的真相）：JSON env 经「ssh docker exec 传参」
#   时，**远端 sshd 的 shell 会把 argv 里的单引号剥掉**（arg 引号消费）⟹ 容器内收到
#   `K={"k":1}`（无单引号）⟹ 再经 `source "${ENVF}"` 时双引号又被 shell 当引用定界剥掉
#   ⟹ 值变 `{k:1}` 非法 JSON ⟹ e2e 从没真正起来过。
#   修法 = 远端 source **前**，把「值含引号/空/空白」的键值用 python repr（单引号重包）
#   兜住中间各层剥引号 → source 后双引号作为值的一部分保留。纯 stdlib，干净解释器。
ENVF="/tmp/mock_env.$$"
printf '%s\n' "${ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/\n\1/g' \
  | python3 -c '
import sys
for line in sys.stdin:
    line = line.rstrip("\n")
    if "=" not in line:
        continue
    k, _, v = line.partition("=")
    if v == "" or any(c in v for c in (" ", "\t", chr(34), chr(39))):
        print(k + "=" + repr(v))
    else:
        print(k + "=" + v)
' > "${ENVF}"
mkdir -p "$(dirname "${OUT}")"
cd /mock_910b || exit 99
set -a; source "${ENVF}"; set +a; rm -f "${ENVF}"
bash scripts/e2e_acceptance.sh --profile production > "${OUT}" 2>&1
echo $? > "${OUT}.exit"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_b4_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

run_combo() {
    local tag="$1"
    local add; add="$(combo_envs "${tag}")" || die "未知组合 ${tag}"
    local envs="${SPEC_BASE},${add}"
    local craw="${CONTAINER_OUT}/${BASE_VER}__${tag}.txt"
    local lraw="${LOCAL_OUT}/${BASE_VER}__${tag}.txt"
    ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
    log "→ ${tag}（$(combo_desc "${tag}")）：production 档 + C48-SMG 1:1 + [${add}]"
    timeout 7200 \
        ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" \
        bash /mock_910b/_b4_run_one.sh "${envs}" "${craw}"
    local trc=$?
    [ "${trc}" = "124" ] && log "⚠ ${tag} 触发 7200s 超时"
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${tag}.txt"      "${lraw}"      || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${tag}.txt.exit" "${lraw}.exit" || true
    local rc; rc="$(cat "${lraw}.exit" 2>/dev/null | tail -n1)"; [ -n "${rc}" ] || rc="${trc}"
    log "← ${tag} exit=${rc}；输出 ${lraw}"
    awk '/判定汇总（逐项）/{p=1} p{print} /^====.*====$/{if(p>1)exit; p++}' "${lraw}" 2>/dev/null | head -30
    grep -o '"prompt_tokens":[0-9]*' "${lraw}" 2>/dev/null | tail -1 && log "(prompt_tokens 取自响应末行)"
    return "${rc}"
}

# ---- 主流程 ----
DRY=0; ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --only)    ONLY="$2"; shift 2 ;;
        *) die "未知参数 $1" ;;
    esac
done

if [ "${DRY}" = "1" ]; then
    for t in ${ALL_COMBOS}; do
        log "  计划 ${t}（$(combo_desc "${t}")）: $(combo_envs "${t}")"
    done
    exit 0
fi

install_runner
mkdir -p "${LOCAL_OUT}"

COMBOS="${ALL_COMBOS}"
[ -n "${ONLY}" ] && COMBOS="${ONLY}"
# ★重跑次集支持（B4 第二轮）：环境变量 B4_COMBOS 覆盖组合集合
[ -n "${B4_COMBOS:-}" ] && COMBOS="${B4_COMBOS}"
FAILED=0
for t in ${COMBOS}; do
    run_combo "${t}" || FAILED=1
done
log "完成：本地结果 ${LOCAL_OUT}"
exit "${FAILED}"
