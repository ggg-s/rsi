#!/bin/bash
# 外部压测工具接入 mock —— 宿主侧驱动器（任务 #421/#422，用户 [id:8fj8jw]/[id:6s23yi]）。
#
# ## 触发与语义
#   主人要 mock 能**被外部测试工具压测**：mock vllm 暴露标准 OpenAI API（/v1/completions、
#   /v1/chat/completions，proxy :19202 / multi :19220）⟹ 对外部零依赖。本驱动器把两类
#   vllm 自带 benchmark 客户端接进来：
#     (1) `vllm bench serve`（OpenAI-compatible 内置压测，`serve.py` 2052 行 harness）
#         —— **行为/正确性/稳定性**压测（mock 假算子短路、无真实张量计算；数字无性能参考）。
#     (2) LongCodeBench 载荷等价长代码上下文压测（`_bench_run_longcode.sh`，官方包不可得，
#         用仓内真源码自造长代码语料 + 2 类代码任务）—— 长上下文行为压测。
#
# ## 判据（SR19 诚实）
#   - vllm bench client：`Failed requests == 0` 且 `Successful == num_prompts` ⟹ PASS；
#   - P/D 日志零错误（Traceback/RuntimeError/ValidationError/500/OOM）⟹ 稳定性 PASS；
#   - 长代码工具：每请求 200 + 有输出 + `prompt_tokens >= 目标`（真长上下文）+ P/D 零错误。
#   ★任何 latency/throughput 数字都只记录不判 PASS/FAIL（mock 不测性能）。
#
# ## 用法（宿主侧执行）
#   bash scripts/bench_mock.sh                    # 全部基准用例（快速档）
#   bash scripts/bench_mock.sh bs-dsv4 bs-glm     # 指定用例
#   bash scripts/bench_mock.sh --dry-run          # 只打印计划
#   bash scripts/bench_mock.sh --longcode         # 只跑 LongCodeBench 载荷等价长代码压测
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER_SWITCH="${HERE}/ver_switch.sh"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"

CONTAINER_OUT="/mock_910b/_bench_results"
HOST_199_OUT="/home/mock_910b/_bench_results"
LOCAL_OUT="${HERE}/../_bench_results"
CASE_TIMEOUT="${CASE_TIMEOUT:-2400}"

rdk() { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }
log() { echo "[bench] $*"; }
die() { echo "[bench][FAIL] $*" >&2; exit 1; }
# ★远端 sshd MaxStartups 瞬时抖动（同机多会话共享 19922）会随机扇掉单次连接 ⟹ 上传一律带重试。
scp_retry() {
  local i
  for i in 1 2 3 4 5; do
    scp -q -P "${SSH_PORT}" -o ConnectTimeout=8 "$1" "$2" 2>/dev/null && return 0
    sleep 3
  done
  die "scp ${1##*/} 失败（重试 5 次仍不行）"
}

# ---- 用例清单：name:server-envs(逗号):bench-cfg(逗号) ----
#   bench-cfg = num-prompts,input-len,output-len,request-rate,max-concurrency,model,tokenizer
#   ★bench 目标 = 行为/正确性/稳定性（非重量加载耗时）⟹ 全部用例默认 `MOCK_FAST_WEIGHT_LOAD=1`。
case_spec() {
  case "$1" in
    # DSV4 regress 基线（对齐 e2e regress 档启动 env）
    bs-dsv4)  echo "MOCK_CPU_OFFLOAD_BYTES=206158430208,MOCK_FAST_WEIGHT_LOAD=1:4,48,8,2,4,dsv4,/mock_910b/fake_weights/dsv4-w8a8" ;;
    # GLM regress（裸 MooncakeConnectorV1，GLM 假权重；served-model 必须 glm-5 否则 404）
    bs-glm)   echo "MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=plain,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45:4,32,8,2,4,glm-5,/mock_910b/fake_weights/glm52-w4a8c8" ;;
    # C48-SMG 1:1 形态（PP4 层切 + c48smg connector）
    bs-c48smg) echo "MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_TP_SIZE=2,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_PP_NUM_LAYERS=78,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_FAST_WEIGHT_LOAD=1:2,32,8,1,2,glm-5,/mock_910b/fake_weights/glm52-w4a8c8" ;;
    # offload 档（生产参数，逼换出；请求小：IL/OL 落在安全窗口）
    bs-offload) echo "MOCK_CPU_OFFLOAD_BYTES=6466376,MOCK_OFFLOAD_LONG_PROMPT=1,MOCK_FAST_WEIGHT_LOAD=1:6,24,8,1,3,dsv4,/mock_910b/fake_weights/dsv4-w8a8" ;;
    *) return 1 ;;
  esac
}

# ---- LongCodeBench 载荷等价用例 env（喂给 _bench_run_longcode.sh）----
#   LONG_* 见 _bench_run_longcode.sh 顶部注释；默认取仓内 vllm 真代码作语料。
longcode_spec() {
  echo "MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=plain,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45"
}

# ---- 官方 LongCodeQA 数据模式 env（--longcode-official <split>，#425）----
#   ★官方 32K~256K 档 prompt ∈ [15K, 180K] token ⟹ 必须 MML 262144 + 逃生阀。
#   · DSV4：production 档已验证（RoPE 真值 1048576）；与 bs-dsv4 同基线 srv env。
#   · GLM（--longcode-official-glm <split>，C48-SMG 组合）：假权重 config 的
#     max_position_embeddings 已成 262144（2026-10-21 RoPE 抬升，见 50-46 tc4 教训）
#     ⟹ RoPE 表够长 + 逃生阀 + MML=262144 可承载官方档；served glm-5 + glm47/45 parser。
#   ★数据须先同步到 199 宿主 /home/mock_910b/tb/golden/longcodebench_data/（容 /mock_910b 即它）。
official_spec() {
  echo "MODEL_PATH=/mock_910b/fake_weights/dsv4-w8a8,MOCK_CPU_OFFLOAD_BYTES=206158430208,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=dsv4,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"
}
#   GLM-C48-SMG 骨架（sangfor-GLM5.2-w4a8c8-C48-SMG-config-v2，见 docs/50-46）：
#     c48smg KV（MultiConnector{MooncakeConnectorV1(plain) + AscendStoreConnector}）+ PP4 层切 22,20,20,16
#     + TP2 + MML=262144 + 逃生阀；served glm-5 + glm47/45。★DP/batched/seqs/adconf 渐进叠加见任务 #426。
glm_official_spec() {
  echo "MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"
}

install_runner() {
  # 上传容器侧部件到 199 的 bind-mount（容器 /mock_910b 即宿主 /home/mock_910b）
  local t
  for f in _bench_run_one.sh _bench_run_longcode.sh _bench_run_mixed.sh; do
    t="/tmp/${f}.$$"
    cp "${HERE}/${f}" "${t}"
    scp_retry "${t}" "${SSH_HOST}:/home/mock_910b/${f}"
    rm -f "${t}"
  done
  ssh -p "${SSH_PORT}" "${SSH_HOST}" mkdir -p /home/mock_910b/mock_packages/bench || true
  scp_retry "${HERE}/../mock_packages/bench/longcode_client.py" \
    "${SSH_HOST}:/home/mock_910b/mock_packages/bench/longcode_client.py"
  scp_retry "${HERE}/../mock_packages/bench/bench_client.py" \
    "${SSH_HOST}:/home/mock_910b/mock_packages/bench/bench_client.py"
  scp_retry "${HERE}/../mock_packages/bench/build_mini_benches.py" \
    "${SSH_HOST}:/home/mock_910b/mock_packages/bench/build_mini_benches.py"
}

run_case() {
  local name="$1"
  local spec; spec="$(case_spec "${name}")" || die "未知用例 ${name}"
  local srv bench; srv="${spec%%:*}"; bench="${spec#*:}"
  local cdir="${CONTAINER_OUT}/bench__${name}"
  local ldir="${LOCAL_OUT}/bench__${name}"

  rdk bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true

  log "→ 用例 ${name}（srv='${srv}' bench='${bench}'，超时 ${CASE_TIMEOUT}s）"
  timeout "${CASE_TIMEOUT}" \
    ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" \
    bash /mock_910b/_bench_run_one.sh "${srv}" "${bench}" "${cdir}"
  local trc=$?
  [ "${trc}" = "124" ] && log "⚠ 用例 ${name} 触发超时（${CASE_TIMEOUT}s）"

  mkdir -p "${ldir}"
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/bench__${name}/summary.txt"   "${ldir}/summary.txt"  2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/bench__${name}/bench_serve.log" "${ldir}/bench_serve.log" 2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/bench__${name}/server.log"     "${ldir}/server.log"     2>/dev/null || true

  # ---- 判据：client 0 失败 + 成功数 == 期望 + P/D/proxy 日志零错误 ----
  local rc suc fail np serr
  rc="$(grep -E '^bench_rc=' "${ldir}/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)"
  suc="$(grep -E '^successful=' "${ldir}/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)"
  fail="$(grep -E '^failed=' "${ldir}/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)"
  np="$(grep -E '^num_prompts=' "${ldir}/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)"
  serr="$(grep -E '^server_errors=' "${ldir}/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)"
  [ -n "${rc:-}" ] || rc=255
  [ -n "${suc:-}" ] || suc=-1
  [ -n "${fail:-}" ] || fail=-1
  [ -n "${np:-}" ] || np=0
  [ -n "${serr:-}" ] || serr=0

  if [ "${suc}" -ge "${np:-0}" ] && [ "${fail:-1}" = "0" ] && [ "${serr:-1}" = "0" ] && [ "${rc:-255}" = "0" ]; then
    log "✅ ${name} PASS（successful=${suc}/${np} failed=${fail} server-errors=${serr} rc=${rc}）"
    return 0
  fi
  log "❌ ${name} FAIL（successful=${suc}/${np} failed=${fail} server-errors=${serr} rc=${rc}）→ ${ldir}/summary.txt"
  return 1
}

# ---- LongCodeBench 跑法（长代码上下文压测；--longcode 载荷等价 / --longcode-official <split> 官方数据）----
run_longcode() {
  local name="longcode"
  local split="${LONGBENCH_OFFICIAL:-}"
  local srv lmodel_ovr=""
  if [ -n "${split}" ]; then
    if [ "${LONGBENCH_MODE:-}" = "glm" ]; then
      srv="$(glm_official_spec)"
      lmodel_ovr="glm-5"
    else
      srv="$(official_spec)"
    fi
  else
    srv="$(longcode_spec)"
  fi
  local cdir="${CONTAINER_OUT}/longcode"
  local ldir="${LOCAL_OUT}/longcode"
  rdk bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
  if [ -n "${split}" ]; then
    if [ "${LONGBENCH_MODE:-}" = "glm" ]; then
      log "→ LongCodeBench 官方数据压测（GLM-C48-SMG 底座 MML=262144 + LQA ${split} 档，--official ${split}）"
    else
      log "→ LongCodeBench 官方数据压测（DSV4 MML=262144 + LQA ${split} 档，--official ${split}）"
    fi
  else
    log "→ LongCodeBench 载荷等价压测（GLM regress + 仓内长代码语料，目标 ≥${LONGBENCH_TARGET:-700} token/上下文）"
  fi
  # ★ssh 不转发本地 env ⟹ LONGBENCH_* 旋钮必须经 docker exec -e 显式传进容器（否则 runner 里
  #   ${LONGBENCH_ROUNDS:-1} 读不到、长稳连打退化成单轮）。值无空格，直接拼 docker exec 参数。
  local ln_args=""
  for _v in LONGBENCH_NUM LONGBENCH_TARGET LONGBENCH_OUTLEN LONGBENCH_CONC \
            LONGBENCH_ROUNDS LONGBENCH_DURATION LONGBENCH_DATA LONGBENCH_CORPUS LONGBENCH_MODEL; do
    if [ -n "${!_v:-}" ]; then ln_args="${ln_args} -e ${_v}=${!_v}"; fi
  done
  timeout "${CASE_TIMEOUT}" \
    ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec ${ln_args} "${CONTAINER}" \
    bash /mock_910b/_bench_run_longcode.sh "${srv}" "${cdir}" "${split}" "${lmodel_ovr}"
  local trc=$?
  [ "${trc}" = "124" ] && log "⚠ longcode 触发超时（${CASE_TIMEOUT}s）"
  rdk bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true

  mkdir -p "${ldir}"
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/longcode/longcode_summary.txt" "${ldir}/longcode_summary.txt" 2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/longcode/longcode_client.log"   "${ldir}/longcode_client.log"   2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/longcode/longcode_result.json"  "${ldir}/longcode_result.json"  2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/longcode/multi/p0.log"          "${ldir}/p0.log" 2>/dev/null || true
  scp -q -P "${SSH_PORT}" "${SSH_HOST}:${HOST_199_OUT}/longcode/multi/d0.log"          "${ldir}/d0.log" 2>/dev/null || true

  local crc serr verdict opsplit
  crc="$(grep -E '^client_rc='      "${ldir}/longcode_summary.txt" 2>/dev/null | cut -d= -f2)"
  serr="$(grep -E '^server_errors=' "${ldir}/longcode_summary.txt" 2>/dev/null | cut -d= -f2)"
  verdict="$(grep -E '^client_verdict=' "${ldir}/longcode_summary.txt" 2>/dev/null | cut -d= -f2-)"
  opsplit="$(grep -E '^official_split=' "${ldir}/longcode_summary.txt" 2>/dev/null | cut -d= -f2-)"
  [ -n "${crc:-}" ] || crc=255
  [ -n "${serr:-}" ] || serr=1
  if [ "${crc:-}" = "0" ] && [ "${serr:-1}" = "0" ] && grep -q "\[longcode] PASS" <<<"${verdict}"; then
    log "✅ longcode PASS（官方=${opsplit:-载荷等价} client-rc=0 server-errors=${serr} ${verdict}）→ ${ldir}/longcode_result.json"
    return 0
  fi
  log "❌ longcode FAIL（官方=${opsplit:-载荷等价} client-rc=${crc} server-errors=${serr} ${verdict:-<no verdict>}）→ ${ldir}/longcode_summary.txt"
  return 1
}

# ---- 层2 混合 bench（阶段2，#460）：一次引擎承载多个已知推理 bench（引擎复用） ----
run_mixed() {
  local bnames="${BENCH_NAMES:?--bench 需 <name|all>}"
  local man="${ROOT}/_c48smg_artifacts/risk/bench_manifest.tsv"
  if [ "${bnames}" = "all" ]; then
    bnames="$(python3 - "$man" <<'PYEOF'
import sys
out=[]
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.rstrip("\n")
    if line.startswith("#") or not line.strip():
        continue
    c = line.split("\t")
    if len(c) > 10 and c[0] != "name" and c[10] in ("1", "true", "yes"):
        out.append(c[0])
print(",".join(out))
PYEOF
    )"
  fi
  [ -z "${bnames}" ] && die "--bench ${BENCH_NAMES} 无有效行（manifest 无 enabled=1 行；需先下载数据）"
  local srv; srv="$(glm_official_spec)"   # GLM-C48-SMG preset（层2 贴近客户请求在真实 C48 形态上压）
  local out="${LOCAL_OUT}/mixed"
  rm -rf "${out}"; mkdir -p "${out}"
  log "mixed bench: ${bnames}（srv = ${srv}）cov=${BENCH_COV:-0}"
  ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec -e COV_MODE="${BENCH_COV:-0}" "${CONTAINER}" \
    bash /mock_910b/_bench_run_mixed.sh \
    "${srv}" /mock_910b/_bench_results/mixed "${bnames}" "${BENCH_COV:-0}" \
    > "${out}/mixed_run.log" 2>&1
  local rc=$?
  scp_retry "${SSH_HOST}:/home/mock_910b/_bench_results/mixed/mixed/." "${out}/" \
    || true
  if [ -f "${out}/mixed_summary.txt" ]; then
    log "mixed 汇总（远端）：$(tr '\n' ';' < "${out}/mixed_summary.txt")"
  else
    log "⚠ 远端 ${out} 无 mixed_summary.txt（未见 mixed_run.log 尾部：）"
    tail -5 "${out}/mixed_run.log"
  fi
  if [ "${rc}" = "0" ] && grep -qE '^client_rc=0$|client_rc=0' "${out}/mixed_summary.txt" 2>/dev/null; then
    log "✅ mixed bench PASS（client_rc=0）→ ${out}"
    return 0
  fi
  log "❌ mixed bench FAIL（rc=${rc}）→ ${out}"
  return 1
}

# ---- 主流程 ----
DRY=0; LONGCODE=0; BENCH_NAMES=""; BENCH_COV=0; declare -a WANT=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --longcode) LONGCODE=1; shift ;;
    --longcode-official) LONGCODE=1; LONGBENCH_OFFICIAL="${2:?--longcode-official 需 split（32K/64K/128K/256K）}"; LONGBENCH_MODE=dsv4; shift 2 ;;
    --longcode-official-glm) LONGCODE=1; LONGBENCH_OFFICIAL="${2:?--longcode-official-glm 需 split（32K/64K/128K/256K）}"; LONGBENCH_MODE=glm; shift 2 ;;
    --timeout) CASE_TIMEOUT="${2:?--timeout 需秒数}"; shift 2 ;;
    --bench) BENCH_NAMES="${2:?--bench 需 <name|all|a,b,c>}"; shift 2 ;;
    --cov) BENCH_COV=1; shift ;;
    bs-*) WANT+=("$1"); shift ;;
    *) die "未知参数 $1" ;;
  esac
done
# 无参数 → 默认两用例；显式 --longcode[--official] 且未给 bs-* → 只跑 longcode（不拖 bs）
if [ "${#WANT[@]}" -eq 0 ] && [ "${LONGCODE}" != "1" ] && [ -z "${BENCH_NAMES}" ]; then
  WANT=(bs-dsv4 bs-glm)
fi

log "基线=${BASE_VER} 容器=${CONTAINER} 用例=${WANT[*]} longcode=${LONGCODE} official=${LONGBENCH_OFFICIAL:-载荷等价} bench=${BENCH_NAMES:-none} cov=${BENCH_COV}"
if [ "${DRY}" = "1" ]; then
  for n in "${WANT[@]}"; do log "  计划 ${n}：$(case_spec "$n")"; done
  if [ "${LONGCODE}" = "1" ]; then
    if [ -n "${LONGBENCH_OFFICIAL:-}" ]; then
      if [ "${LONGBENCH_MODE:-}" = "glm" ]; then
        log "  计划 longcode 官方数据（GLM-C48-SMG）：$(glm_official_spec)"
      else
        log "  计划 longcode 官方数据：$(official_spec)"
      fi
    else
      log "  计划 longcode：$(longcode_spec)"
    fi
  fi
  [ -n "${BENCH_NAMES}" ] && log "  计划 mixed bench：${BENCH_NAMES}（srv = $(glm_official_spec)）cov=${BENCH_COV}"
  exit 0
fi

# ★ver_switch 内部 scp 无重试；远端 sshd MaxStartups 瞬时抖动（同机多会话共享）会随机扇掉单次连接
#   ⟹ 外层重试（ver_switch 幂等，重跑安全）。
_ver_try=0
until bash "${VER_SWITCH}" "${BASE_VER}"; do
  _ver_try=$((_ver_try + 1))
  if [ "${_ver_try}" -ge 3 ]; then
    die "ver_switch ${BASE_VER} 失败（重试 ${_ver_try} 次仍不行）"
  fi
  log "ver_switch 重试 ${_ver_try}/3（远端 sshd 瞬时连接抖动）"
  sleep 4
done
install_runner
mkdir -p "${LOCAL_OUT}"

FAILED=0
for n in "${WANT[@]}"; do
  run_case "${n}" || FAILED=$((FAILED + 1))
done
if [ "${LONGCODE}" = "1" ]; then
  run_longcode || FAILED=$((FAILED + 1))
fi
if [ -n "${BENCH_NAMES}" ]; then
  run_mixed || FAILED=$((FAILED + 1))
fi
log "完成；本地结果 ${LOCAL_OUT}"
exit "${FAILED}"
