#!/bin/bash
# 137 真实推理参数 × mock/加严 —— 用例真跑驱动器（任务 #357，`docs/50-34` 用例落地）。
#
# ## 目的
#   把 `docs/50-34` 设计的 TC-137-1~8 在**指定 v0.23 基线**的容器内真跑，逐门采集
#   实测态（PASS/FAIL/NA/PARTIAL），回填判据。★GLM 轮复用（换用例清单即可）。
#
# ## 与 `ver_acceptance.sh` 的关系
#   `ver_acceptance.sh` 跑**标准三档**（无额外 env）；本脚本跑 **137 专用用例**
#   （需 `MOCK_SPECULATIVE=1` / `MOCK_MAX_MODEL_LEN` 覆盖等）⟹ 单独一个驱动器。
#   ★同样纪律：宿主切基线 → 上传容器侧 runner → 容器内跑 → scp 拉回。
#
# ## 用法（**宿主侧**执行）
#   bash scripts/run_137_testcases.sh            # 跑全部 TC-137 用例（v023 基线）
#   bash scripts/run_137_testcases.sh tc1 tc2    # 只跑指定用例
#   bash scripts/run_137_testcases.sh --dry-run  # 只打印计划
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VER_SWITCH="${HERE}/ver_switch.sh"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"

CONTAINER_OUT="/mock_910b/_137_results"
HOST_199_OUT="/home/mock_910b/_137_results"
LOCAL_OUT="${HERE}/../_137_results"
# ★每用例墙钟超时（防 ssh→docker exec 长跑偶发挂起拖死整批；--timeout 覆盖）
CASE_TIMEOUT="${CASE_TIMEOUT:-1200}"

rdk() { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }
log() { echo "[137] $*"; }
die() { echo "[137][FAIL] $*" >&2; exit 1; }

# ---- 用例清单（名:profile:env；env 用空格分隔的 KEY=VAL）----
# ★与 `docs/50-34` §二 总表一一对应。
case_spec() {
    case "$1" in
        tc1) echo "regress::" ;;                                   # 137 基线功能
        # ★★tc2 慢的根因（2026-10-15 亲验，py-spy）：D 侧开 mtp 后 `profile_run`（KV 池容量探测
        #   的 dummy run）会走 MTP draft 前向 ⟹ `deepseek_v4_mtp.py:124` 做
        #   `[max_num_batched_tokens, hc_mult=4, hidden_size=4096]` 的 **CPU 大张量 add**
        #   （真机在 NPU 瞬时；mock 落 CPU ⟹ 分钟级；EngineCore 每 60s 报
        #   `patch_shm_broadcast.py:74 No available shared memory broadcast block`，无 Traceback）。
        #   ⟹ 降 `MOCK_MAX_NUM_BATCHED_TOKENS`（投机下 D 的 max_num_scheduled_tokens 跟随）16× 以缩规模。
        #   ★非缺陷、非真源码 bug（mock 环境结构性代价，见 memory `mock_910b_mtp_mock_profile_run_cpu_heavy`）。
        tc2) echo "regress::MOCK_SPECULATIVE=1 MOCK_MAX_NUM_BATCHED_TOKENS=512" ;;  # + D 侧 mtp（CV7 豁免）；★降负载用 512（256 会触发 npu_hc_pre_v2 host-check 报 hc=256 ⟹ 引擎初始化失败；512 已验过 hc_pre）
        tc3) echo "production::" ;;                                # offload 逼换出
        tc4) echo "offload::" ;;                                   # KV 内容/身份（多请求）
        # ★★tc5 判据修正（2026-10-15 亲验）：UP-001 修复**已在本 v0.23 基线**（`vllm_src/.../block_table.py:364`
        #   `virtual_block_size = bs×cp×cr` + `vllm_ascend_src/.../block_table.py:47` `cdiv(...,cr)`）⟹
        #   两侧**同口径缩放** ⟹ 越界阈值从旧 `MML/4` 变为 **`MML`**（不再有口径错配）。
        #   ⟹ **本用例性质 = 验证 L1 越界显式化挂点正常**（非"逼出 UP-001 真缺陷"）；
        #   期望 **L8 PASS（零 oob）**——若真越界则 FAIL（如实）。负载：prompt+output > MML(4096) ⇒ repeat=400。
        #   ★seqs=1 对齐 137 P 真值。★注意总长跨 block_size 第二块边界会先撞 `50-16` §2 IndexError。
        tc5) echo "regress::MOCK_MAX_MODEL_LEN=4096 MOCK_MAX_NUM_SEQS=1 MOCK_PROFILE_HUGE_PROMPT=1 MOCK_PROFILE_HUGE_REPEAT=400" ;;  # L1 武装+零越界验证（MML=4096 ⟹ 阈值 4096）
        tc6) echo "regress::MOCK_PROFILE_HUGE_PROMPT=1 MOCK_PROFILE_HUGE_REPEAT=520" ;;  # 长负载（逼 L1）
        tc7) echo "regress::" ;;                                   # CV3/CV4 时序/HCCL 零违例（= TC-137-7，同 TC-137-1 档）
        tc8) echo "regress::" ;;                                   # L2/L3 显式 NA 确认（= TC-137-8，同 TC-137-1 档）
        # ★★tcN1（任务 #373，集群历史参数 N1）：**生产 MML=262144 的 slot-mapping 长上下文边界**。
        #   动机（`docs/50-40` §三 N1）：真实集群 MML 到 262144（256K），而 mock 基线 1024 结构性够不着；
        #   UP-001 类「slot-mapping 列越界」**只在长上下文暴露**，故按生产 MML 逼近。
        #   ★杠杆 = production 档 + `MOCK_PROFILE_HUGE_REPEAT=3200` ⟹ prompt ≈ **67201 token**
        #     （★实测 tokenizer 速率 = **21.00 token/repeat**，见下方实测注；67201 > MML/4=65536 ⟹
        #      跨过旧 UP-001 致命阈值，真正压到 slot-mapping 的长上下文边界）。
        #   ★★**预期（须真跑验证）**：本 v0.23 基线**两侧均已修 UP-001**（`vllm_src/.../block_table.py:364`
        #     kernel `virtual_block_size = bs×CP×COMPRESS_RATIO` + `vllm_ascend_src/.../block_table.py:47`
        #     调用点 `cdiv(...,compress_ratio)` **同口径缩放**）⟹ 越界阈值从旧 `MML/4` 抬到 **`MML`**
        #     ⟹ **预期 L8(L1) PASS（零 oob）**（67201 < MML=262144 ⟹ 合法）。★若真报 oob ⟹ 真缺陷，如实标 FAIL。
        #   ★★为什么这是"用历史真实参数挖 bug"的正解：**换了个版本基线（集群历史 MML）**去压同一挂点；
        #     若该版 kernel 未同口径 ⟹ L1 立刻抓到越界（对比 tc5/tc6 因 MML 小够不着）。
        tcN1) echo "production::MOCK_PROFILE_HUGE_REPEAT=3200" ;;
        # ★★tcDP（任务 #386/#378，2026-10-19）：DSV4 主基线上验证 **DP 开关端到端**
        #   （`MOCK_DP_SIZE=2` ⟹ `--data-parallel-size 2`，对应 255.4 helm 910C-base
        #   "DP4×TP4" 的降尺度形态）。
        #   ★需先有 `mock_kv_transfer_config` 的 **dp_size 联动**（`docs/50-42 §六`：
        #   vllm_ascend `utils.py:1436-1448` 校验 KV Transfer prefill/decode dp_size ==
        #   data_parallel_size，否则 "conflicting data parallel size" 启动前拦截）。
        #   ★★2026-10-19 终值 = **PARTIAL**（诚实记录，非开关缺陷）：
        #     DP2 引擎 4 轮真跑均能启动（DP0/DP1 双 EngineCore + 每侧 2TP×2EP worker、
        #     KV connector 初始化、coordinator "All engine subscriptions received"），
        #     plain 档 **推理成功（POST /v1/completions 200 OK + KV 传输记账）**；
        #     但请求完成后 **VLLM_DP_Coordinator（daemon 进程）退出** ⟹ 前端
        #     `wait_for_completion_or_failure` 检测到 coordinator 死 ⟹ 整条 serve 链
        #     崩（EngineDeadError）⟹ E2E 在判定阶段判 P 未就绪 FAIL。
        #     ★对照：**GLM tcgdp（同 DP2+plain）exit 0 全 PASS** ⟹ 差异系 DSV4 模型/
        #     拓扑 × DP coordinator daemon 生命周期在 mock 环境的相互作用（coordinator
        #     是 vllm 内部纯 Python/ZMQ，非 mock 层），**不在 dp_size 开关缺陷范围**。
        #     #378/#386 端到端以 **GLM tcgdp PASS** 为达成判据（DSV4 DP2 coordinator
        #     生命周期留作后续 v0.30+ 或专项深挖，非阻塞）。
        tcDP) echo "regress::MOCK_DP_SIZE=2" ;;
        # ★★tcA* 档（2026-10-20，主人 [id:5b3mls]「不做参数缩放，是否一致？可以就加对齐用例真跑」）：
        #   不缩放对齐 = **真实集群值**原样透传 + 容器真跑（E2E 层，非 argv 层）。§二判「价值足」的补跑：
        #   ● tcA1 = batched 8192（集群真实最大）⟹ regress 档基础保持，仅透传真实 batched。
        #   ● tcA2 = seqs 32（集群真实值）+ 8 并发请求（L2 期望笔数 = TP(2)×请求(8) = 16）。
        #   ● tcA3 = MML 200000（集群真实值，非 262144 的降档）⟹ production 档自动尊重外部预设
        #     MML（`_PRESET` 机制：外部预设 MOCK_MAX_MODEL_LEN=200000 ⟹ production 不覆盖 262144）。
        #     ★配合 REPEAT=3200（prompt≈67201 token）压到**该 MML 基底**的旧 UP-001 阈值
        #       MML/4=50000 ⟹ 与 tcN1（MML 262144）同口径取证的第二个 MML 基底。
        #   ★PP=2/4 真跑（世界大小 pp×tp）需 KV 分组结构联动验证 ⟹ 单独 PP 专项，非本批（§二已标）。
        tcA1) echo "regress::MOCK_MAX_NUM_BATCHED_TOKENS=8192" ;;
        tcA2) echo "regress::MOCK_MAX_NUM_SEQS=32 MOCK_PROFILE_REQ_COUNT=8" ;;
        tcA3) echo "production::MOCK_MAX_MODEL_LEN=200000 MOCK_PROFILE_HUGE_REPEAT=3200" ;;
        # ★★tcPP（任务 #376 遗留 / N2，主人 [id:3tpfth]「可以跑。跑之前先说一下请求怎么打 + 给指标报告」）：
        #   **PP E2E 专项首跑**（mock 从未容器真跑过 PP，world_size=PP×TP=4 是首个非-2 拓扑）。
        #   档 = regress 基线 + `MOCK_PP_SIZE=2` + DSV4 43 层对半切法 `22,21` + num_layers 校验。
        #   ★★预期与风险（如实预告，docs/50-43 §七）：① mock 只在 world_size=2 验证过，PP 下
        #     worker 分工 / KV 分组 / CV7 声明可能出问题 ⟹ 若引擎起不来/请求不通 **如实标 FAIL/NA**，
        #     下钻修复；② L2 判据按请求数×rank 推导，PP 下每 stage 的 worker 数变化 ⟹ 判据可能需重算。
        #   注：PP 层切法自校验在 `mock_pp_args`（段数==PP_SIZE、和==NUM_LAYERS）⟹ 走 argv 前先拦非法。
        tcPP) echo "regress::MOCK_PP_SIZE=2 MOCK_PP_LAYER_PARTITION=22,21 MOCK_PP_NUM_LAYERS=43" ;;
        *) return 1 ;;
    esac
}

# 容器侧 runner：接受 <profile> <env-str> <out.txt>
install_runner() {
    local tmp="/tmp/_137_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
PROF="${1:?profile}"; ENVS="${2:-}"; OUT="${3:?out}"
# ★空 env 哨兵：ssh→docker exec 链路会把空字符串参数丢掉 ⟹ 用 `NONE` 占位，
#   在此还原成"无 env"。防 `$3: unbound variable`（首跑实测踩到）。
[ "${ENVS}" = "NONE" ] && ENVS=""
# ★★引号拆词修复（2026-10-15 实测）：ssh 会把本地多个 argv **空格拼接**成单个远端命令串
#   ⟹ 含空格的 env 串（如 `A=1 B=2`）在远端被拆成**多个 argv** ⟹ `$3`(OUT) 错位 ⟹
#   结果写到错文件名 / 判成"无 such file"（tc5/tc6 首跑即此坑）。
#   ⟹ 驱动侧用 `,` 连接 env（**无空格**），此处还原成空格供 `env` 前缀用。
ENVS="${ENVS//,/ }"
mkdir -p "$(dirname "${OUT}")"
cd /mock_910b || exit 99
# ENVS = "KEY=VAL KEY2=VAL2"（空则不前置）⟹ env 前缀只作用于本次 e2e
if [ -n "${ENVS}" ]; then
  # shellcheck disable=SC2086
  env ${ENVS} bash scripts/e2e_acceptance.sh --profile "${PROF}" > "${OUT}" 2>&1
else
  bash scripts/e2e_acceptance.sh --profile "${PROF}" > "${OUT}" 2>&1
fi
echo $? > "${OUT}.exit"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_137_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

run_case() {
    local name="$1"
    local spec; spec="$(case_spec "${name}")" || die "未知用例 ${name}"
    local prof envs; IFS=':' read -r prof _ envs <<< "${spec}"
    [ -n "${envs}" ] || envs="NONE"   # ★空 env 哨兵（防 ssh 链路丢空参数）
    # ★★引号拆词修复（2026-10-15）：env 串里的空格经 `ssh ... docker exec ... bash <script>`
    #   会被 ssh 拼接后**拆成多个 argv** ⟹ `$3`(OUT) 错位 ⟹ 结果文件写错名/判"无 such file"。
    #   ⟹ 用 `,` 连接（无空格），容器侧 runner 还原成空格。
    envs="${envs// /,}"
    local craw="${CONTAINER_OUT}/${BASE_VER}__${name}.txt"
    local lraw="${LOCAL_OUT}/${BASE_VER}__${name}.txt"
    # ★每用例前置清理（防上个用例残留 P/D/proxy 占端口 + shm 累积致引擎初始化抖动，见 docs/50-19 §4）
    rdk bash /mock_910b/_137_cleanup.sh >/dev/null 2>&1 || true

    log "→ 用例 ${name}（profile=${prof} env='${envs}'，超时 ${CASE_TIMEOUT}s）"
    # ★超时兜底（★实测教训 2026-10-15）：ssh→docker exec 长跑**偶发挂起**（宿主无 docker exec
    #   进程但 ssh 常驻），无 timeout 会**整批卡死**。加 timeout：到点强杀 ssh ⟹ 该用例判超时，
    #   批次继续（不连累后续用例）。
    timeout "${CASE_TIMEOUT}" \
        ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" \
        bash /mock_910b/_137_run_one.sh "${prof}" "${envs}" "${craw}"
    local trc=$?
    [ "${trc}" = "124" ] && log "⚠ 用例 ${name} 触发超时（${CASE_TIMEOUT}s）⟹ 判 FAIL/TIMEOUT，继续下一用例"
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${name}.txt"      "${lraw}"      || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/${BASE_VER}__${name}.txt.exit" "${lraw}.exit" || true
    local rc; rc="$(cat "${lraw}.exit" 2>/dev/null | tail -n1)"; [ -n "${rc}" ] || rc="${trc}"
    log "← 用例 ${name} exit=${rc}；输出 ${lraw}"
    # 打印判定汇总段（便于主代理当场看）
    awk '/判定汇总（逐项）/{p=1} p{print} /^====.*====$/{if(p>1)exit; p++}' "${lraw}" 2>/dev/null | head -30
    # 用例后清理（释放 P/D/proxy + shm，避免污染下一用例）
    rdk bash /mock_910b/_137_cleanup.sh >/dev/null 2>&1 || true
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
if [ "${DRY}" = "1" ]; then
    for n in "${WANT[@]}"; do log "  计划：$(case_spec "$n")"; done
    exit 0
fi

# 切基线（幂等；已在目标版则跳过重复复制，但脚本自身幂等安全）
bash "${VER_SWITCH}" "${BASE_VER}" || die "ver_switch ${BASE_VER} 失败"
install_runner
mkdir -p "${LOCAL_OUT}"

FAILED=0
for n in "${WANT[@]}"; do
    run_case "${n}" || FAILED=$((FAILED+1))
done
log "完成：${#WANT[@]} 用例，本地结果目录 ${LOCAL_OUT}"
exit "${FAILED}"
