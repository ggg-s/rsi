#!/bin/bash
# GLM-5.2 真实推理参数 × mock/加严 —— 用例真跑驱动器（任务 #369，`docs/50-38` §二 用例落地）。
#
# ## 目的
#   把 `docs/50-38` 设计的 TC-GLM-1~8 在 **v0.23 基线**容器内真跑，逐门采集实测态
#   （PASS/FAIL/NA/PARTIAL），回填判据。★复用 `run_137_testcases.sh` 的机制（换用例清单
#   + GLM 专用 env）。
#
# ## 与 `run_137_testcases.sh` 的差异（GLM 轮新增）
#   - `MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8`（GLM 假权重，模型无关生成器产物）；
#   - `MOCK_KV_CONNECTOR=plain`（★S4 G5：GLM 真机第二连接器是 `AscendStoreConnector`，
#     mock **未覆盖**；故 E2E 改用 mock 已支持的**裸 `MooncakeConnectorV1`**（P→D 直传），
#     结果显式标注「KV 第二通路（AscendStore）未覆盖」）；
#   - GLM 走 SFA attention（非 MLA）+ w4a8c8 量化 + 78 层；投机**本轮不开**（S4 G6，先跑基线）。
#
# ## 用法（**宿主侧**执行）
#   bash scripts/run_glm_testcases.sh            # 跑全部 TC-GLM 用例（v023 基线）
#   bash scripts/run_glm_testcases.sh tc1 tc3    # 只跑指定用例
#   bash scripts/run_glm_testcases.sh --dry-run  # 只打印计划
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VER_SWITCH="${HERE}/ver_switch.sh"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"

CONTAINER_OUT="/mock_910b/_glm_results"
HOST_199_OUT="/home/mock_910b/_glm_results"
LOCAL_OUT="${HERE}/../_glm_results"
CASE_TIMEOUT="${CASE_TIMEOUT:-1800}"

# ★GLM 公共 env（所有用例共享）：模型路径 + 裸 MooncakeConnectorV1。
#   ★用 `,`（无空格）作分隔符（对齐 run_137 的 ssh 拆词修复）。
GLM_COMMON="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=plain"

rdk() { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }
log() { echo "[GLM] $*"; }
die() { echo "[GLM][FAIL] $*" >&2; exit 1; }

# ---- 用例清单（名:profile:env；env 用空格分隔的 KEY=VAL）----
# ★与 `docs/50-38` §2.2 总表一一对应。★GLM_COMMON 由 runner 前置拼接。
case_spec() {
    case "$1" in
        tc1) echo "regress::" ;;                                   # TC-GLM-1 基线四层（L1/CV1/CV2/CV7/L7）
        tc2) echo "regress::" ;;                                   # TC-GLM-2 w4a8 权重链（L7 + 层1；= tc1 档，w4a8 链在加载期必然走）
        tc3) echo "regress::" ;;                                   # TC-GLM-3 CV7 几何重算（= tc1 档，CV7 在 P→D 传输时跑）
        # TC-GLM-4：L1 逼触发 —— GLM 无 compress_ratios ⟹ 阈值=MML ⟹ 「≥阈值」∩「≤MML」=∅ ⟹
        #   ★结构性不可 arm ⟹ 期望 NA。用长 prompt 逼近 MML 上限验证「合法输入下零 oob」。
        #   ★★必须加 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`（2026-10-16 真跑暴露）：
        #     真 GLM config 的 `max_position_embeddings=1048576` 且**无 `rope_scaling`**；
        #     假 config 依"合法精简 5 参数"把它降到 **1024**（GLM 无 rope_scaling 抬高
        #     derived_max ⟹ derived 停在 1024 ⟹ MML=4096 被 vllm pydantic **硬拒 ⟹ 引擎起不来**）。
        #     ★对照：DSV4 假 config **有** `rope_scaling{factor:16, original:65536}`（真 config 也有）
        #     ⟹ derived_max 被抬到很大 ⟹ DSV4 的 MML=4096 **能起**（137 tc5 实测启动 PASS）。
        #     ⟹ GLM 本用例必须走上游逃生阀（同 production 档做法，`model.py:2222-2232`）。
        #   ★期望 **NA**（阈值==MML ⟹ 合法输入下结构性不可 arm；对齐 137 TC-137-5 判决）。
        #   ★★REPEAT 校准（2026-10-16 GLM tokenizer 实测，禁按词数估算）：
        #     `_HUGE_UNIT`（115 字符）在 **GLM** 上 ≈ **21 token/repeat**（DSV4 仅 ≈10.5）。
        #   ★★逃生阀不适配本用例（2026-10-16 真跑暴露，两轮下钻）：
        #     首跑 `REPEAT=400`（DSV4 标定值）在 GLM 上 = **8401 token** ⟹ 双失败：
        #       (a) > MML=4096 ⟹ vllm **400 拒绝**（未达 kernel）；
        #     二跑 `REPEAT=170`（3571 token，加 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 抬 MML 到 4096）：
        #       引擎起、L1 武装，但请求 **500** —— 真根因（逐帧亲验）：
        #         `sfa_v1.py:392 get_cos_and_sin_mla` → `rotary_embedding.py:92 _cos_cache[positions]`
        #         → **`IndexError: index 1024 is out of bounds for dimension 0 with size 1024`**
        #       ⟹ 逃生阀只抬 **MML 校验**，**RoPE cos/sin 表仍绑 `max_position_embeddings=1024`**
        #       （真源码 model.py:2243 警告原文："positions exceeding derived_max_model_len …
        #        cause a CUDA array out-of-bounds error"，**实测命中**）。
        #     ⟹ **结论**：GLM 合法可用长度 = `max_position_embeddings=1024`（非阀抬的 MML）；
        #        逃生阀对本用例**不可用**（只会把"非法输入"从 400 变成更晚的 500）。
        #   ★最终设计：**不加逃生阀**（默认 MML=1024 == derived_max ⟹ 校验天然通过），
        #     `REPEAT=40` ⟹ ~841 token（≈82% MML，**合法近上限**）⟹ 真跑「合法大 prompt、L1 武装且零 oob」。
        #     （实测表：r=40→~841 / r=50→1051 越界）
        tc4) echo "regress::MOCK_MAX_MODEL_LEN=1024,MOCK_MAX_NUM_SEQS=1,MOCK_PROFILE_HUGE_PROMPT=1,MOCK_PROFILE_HUGE_REPEAT=40" ;;
        # TC-GLM-5：L3 hook 装载确认（= tc1 档，看 L8c 是否 PASS）
        tc5) echo "regress::" ;;
        # ★★TC-GLM-6/7（offload L5/L6/CV8 + L2 显式 NA 确认）—— profile 修正（2026-10-16 真跑暴露）：
        #   GLM E2E 走 `MOCK_KV_CONNECTOR=plain`（裸 MooncakeConnectorV1，因 AscendStore 未覆盖）
        #   ⟹ **不能**用 `offload` 档：offload 档会挂 SimpleCPUOffload 子连接器，与 plain 互斥
        #   ⟹ 启动脚本对 `plain` 变体**不挂** offload ⟹ 路径不存在 ⟹ L5 判"offload 未启用"**FAIL**
        #   （实测 tc6/tc8 首跑即此：L5 分支③ FAIL）。但 GLM 的 offload 本就**结构性 NA**
        #   （G5：GLM 第二通路=AscendStore，非 SimpleCPUOffload）⟹ 应走 `regress` 档
        #   （裸 connector，无 offload 挂点）。★**精确语义**：`e2e_acceptance.sh:1184` 的 L5/L6
        #   只在 `PROFILE ∈ {offload,production}` 才 record ⟹ regress 档下 L5/L6 **结构性不出现**
        #   （非"标 NA 行"）⟹ GLM E2E **根本不走 offload 通路**，与 G5 结论一致。
        tc6) echo "regress::" ;;
        # TC-GLM-7：L2 显存搬运 NA 确认（L8b）—— = tc1 档（任何 regress 跑 L8b 都 NA，因未启 sleep-mode）。
        tc7) echo "regress::" ;;
        # TC-GLM-8：多请求（L2 门① 笔数 == TP×请求数）—— 用 regress + 请求数覆盖（不走 offload）。
        tc8) echo "regress::MOCK_PROFILE_REQ_COUNT=6" ;;
        # ★TC-GLM-2554-DP（任务 #386，2026-10-19）：255.4 helm 真实拓扑降尺度 —
        #   `--data-parallel-size 2`（hfc values-dsv4-flash-0731-910c-base 用 DP4×TP4，mock 容器降 DP2）
        #   ⟹ 验证 #378 data-parallel 开关在 GLM 端到端（P/D 各 DP2×TP2）。
        #   ★设计：regress 档 + DP2；若 DP2 致使 worker 过多/超时，回退 DP1 只验启动链。
        tcgdp) echo "regress::MOCK_DP_SIZE=2" ;;
        # ★TC-GLM-2554-KVO（任务 #386/#388，2026-10-19）：vllm 原生 CPU KV offload —
        #   values-dsv4-ascend-910b3 同源参数（但版本降尺度，见下）
        #   ⟹ 验证 #388 开关端到端（GLM regress 基线不破坏）。
        #   ★★2026-10-19 真跑暴露（两处 version-gap，均因 255.4 用**新版 vllm**）：
        #     (a) `--kv-offloading-backend bm` v0.23 argparse 直接拒
        #         "invalid choice: 'bm' (choose from lmcache, native)" ⟹ 换 `native`；
        #     (b) `--kv-offloading-size 1073741824` 在 v0.23 单位是 **GiB**（非 bytes）
        #         ⟹ 1073741824 GiB ×2^30 = 天文 bytes ⟹ OffloadingConnector 分配巨额
        #         CPU 缓冲 ⟹ **OOM Killed** ⟹ 换 **1**（= 1 GiB，对应 255.4 的 1 GiB 意图）。
        #   ★注意：`native` 后端经 vllm/config/vllm.py:784-799 会把
        #     kv_transfer_config.kv_connector **覆盖**为 OffloadingConnector（或
        #     VLLM_USE_SIMPLE_KV_OFFLOAD 时 SimpleCPUOffloadConnector）⟹ 与
        #     `MOCK_KV_CONNECTOR=plain`（mooncake P/D 分离）**互斥**。
        #   ★★2026-10-19 终值：SIZE=1 GiB native ⟹ 引擎起、**worker 死在
        #     `_initialize_kv_caches`**（OffloadingConnector 原生 CPU KV 初始化路径 mock
        #     从未模拟）⟹ **结构性 NA/FAIL（非 #388 开关缺陷）**；该用例仅示"255.4
        #     kv-offloading 形态无法在 v0.23 分离 mock 复现"（version-gap，见 50-42 §七）。
        tcgkv) echo "regress::MOCK_KV_OFFLOAD_SIZE=1,MOCK_KV_OFFLOAD_BACKEND=native" ;;
        *) return 1 ;;
    esac
}

# 容器侧 runner：接受 <profile> <env-str> <out.txt>
install_runner() {
    local tmp="/tmp/_glm_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
PROF="${1:?profile}"; ENVS="${2:-}"; OUT="${3:?out}"
[ "${ENVS}" = "NONE" ] && ENVS=""
# ★ssh 拆词修复（2026-10-15）：驱动侧用 `,` 连接 env（无空格），此处还原成空格。
ENVS="${ENVS//,/ }"
mkdir -p "$(dirname "${OUT}")"
cd /mock_910b || exit 99
if [ -n "${ENVS}" ]; then
  env ${ENVS} bash scripts/e2e_acceptance.sh --profile "${PROF}" > "${OUT}" 2>&1
else
  bash scripts/e2e_acceptance.sh --profile "${PROF}" > "${OUT}" 2>&1
fi
echo $? > "${OUT}.exit"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_glm_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

run_case() {
    local name="$1"
    local spec; spec="$(case_spec "${name}")" || die "未知用例 ${name}"
    local prof envs; IFS=':' read -r prof _ envs <<< "${spec}"
    # ★GLM 公共 env 前置 + 用例 env 合并（用 `,` 连接，无空格）
    local allenv="${GLM_COMMON}"
    [ -n "${envs}" ] && allenv="${allenv},${envs}"
    allenv="${allenv// /,}"
    local craw="${CONTAINER_OUT}/${BASE_VER}__${name}.txt"
    local lraw="${LOCAL_OUT}/${BASE_VER}__${name}.txt"

    # ★用例前置清理（对齐 run_137_testcases.sh:106）：上个用例的 mock P/D/proxy 在 e2e teardown
    #   后可能残留占端口（re-parent 到 PID 1）⟹ 下个个案预检报端口冲突 / 起不来。
    #   本脚本用 TERM 优先 + 具体 PID SIGKILL（★禁 `pkill -KILL`），只清 mock 形态进程。
    rdk bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true

    log "→ 用例 ${name}（profile=${prof} env='${allenv}'，超时 ${CASE_TIMEOUT}s）"
    timeout "${CASE_TIMEOUT}" \
        ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" \
        bash /mock_910b/_glm_run_one.sh "${prof}" "${allenv}" "${craw}"
    local trc=$?
    [ "${trc}" = "124" ] && log "⚠ 用例 ${name} 触发超时（${CASE_TIMEOUT}s）⟹ 判 FAIL/TIMEOUT"
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${name}.txt"      "${lraw}"      || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${name}.txt.exit" "${lraw}.exit" || true
    local rc; rc="$(cat "${lraw}.exit" 2>/dev/null | tail -n1)"; [ -n "${rc}" ] || rc="${trc}"
    log "← 用例 ${name} exit=${rc}；输出 ${lraw}"
    awk '/判定汇总（逐项）/{p=1} p{print} /^====.*====$/{if(p>1)exit; p++}' "${lraw}" 2>/dev/null | head -30
}

# ---- 主流程 ----
DRY=0; declare -a WANT=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --timeout) CASE_TIMEOUT="${2:?--timeout 需一个秒数}"; shift 2 ;;
        tc*) WANT+=("$1"); shift ;;
        *) die "未知参数 $1" ;;
    esac
done
[ "${#WANT[@]}" -gt 0 ] || WANT=(tc1 tc2 tc3 tc4 tc5 tc6 tc7 tc8)

log "基线=${BASE_VER} 容器=${CONTAINER} 用例=${WANT[*]}"
log "GLM 公共 env: ${GLM_COMMON}"
if [ "${DRY}" = "1" ]; then
    for n in "${WANT[@]}"; do log "  计划 ${n}：$(case_spec "$n")"; done
    exit 0
fi

bash "${VER_SWITCH}" "${BASE_VER}" || die "ver_switch ${BASE_VER} 失败"
install_runner
mkdir -p "${LOCAL_OUT}"

FAILED=0
for n in "${WANT[@]}"; do
    run_case "${n}" || FAILED=$((FAILED+1))
done
log "完成：${#WANT[@]} 用例，本地结果目录 ${LOCAL_OUT}"
exit "${FAILED}"
