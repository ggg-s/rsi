#!/bin/bash
# 容器侧 LongCodeBench 长代码上下文压测 runner —— 被 `scripts/bench_mock.sh --longcode[--official]` 复用。
#
# 职责（与 `_bench_run_one.sh` 同构，客户端换成 `longcode_client.py`）：
#   1. 用 `start_multi_pd.sh` 起 1P1D + proxy（keeper 保活 + trap 收尾）；
#   2. 等 proxy 就绪；
#   3. 跑 `longcode_client.py`（纯标准库 OpenAI client）：
#      · 默认 = 载荷等价（仓内真源码语料 + 2 类代码任务）
#      · 第 3 参给 split（32K/64K/128K/256K） = 官方 LongCodeQA 数据模式（#425）
#        ★官方模式要求 mock 侧 max-model-len ≥ 档位（由 bench_mock.sh 喂 DSV4+MML=262144 env）
#   4. 解析客户端汇总作判据；TERM keeper 收尾。
#
# 用法（容器内）:
#   bash _bench_run_longcode.sh <server-envs(逗号)> <out-dir> [official-split]
#     server-envs: KEY=VAL,KEY=VAL；official-split 空 = 载荷等价
#   env 可覆盖：LONGBENCH_NUM=4 / LONGBENCH_TARGET=700 / LONGBENCH_OUTLEN=8 /
#               LONGBENCH_CONC=4 / LONGBENCH_CORPUS=/mock_910b / LONGBENCH_MODEL=glm-5 /
#               LONGBENCH_DATA=/mock_910b/tb/golden/longcodebench_data/LQA
set -uo pipefail

SRV_ENVS="${1:-}"
OUT="${2:-/mock_910b/_bench_results}"
OFFSPLIT="${3:-${LONGBENCH_OFFICIAL:-}}"
LMODEL_OVERRIDE="${4:-}"
mkdir -p "${OUT}"
cd /mock_910b || exit 99
# ★逗号是"条目"分隔；值内部可含逗号（如 MOCK_PP_LAYER_PARTITION=22,20,20,16）⟹
#   只在「逗号后跟 KEY=」处切分（naive //,/  会把层切表炸成裸词 ⟹ env: '20': No such file）。
SRV_ENVS="$(printf '%s\n' "${SRV_ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/ \1/g')"
[ -n "${SRV_ENVS}" ] && echo "[longcode] srv-envs='${SRV_ENVS}'"
[ -n "${OFFSPLIT}" ] && echo "[longcode] 官方数据模式 split=${OFFSPLIT}"
[ -n "${LMODEL_OVERRIDE}" ] && echo "[longcode] model override=${LMODEL_OVERRIDE}"

PROXY_PORT="19220"
NUM="${LONGBENCH_NUM:-4}"
TARGET="${LONGBENCH_TARGET:-700}"
OUTLEN="${LONGBENCH_OUTLEN:-8}"
CONC="${LONGBENCH_CONC:-4}"
CORPUS="${LONGBENCH_CORPUS:-/mock_910b}"
# 官方模式服务名为 dsv4（官方 spec 的 MOCK_SERVED_MODEL_NAME=dsv4）；载荷等价默认 glm-5。
# 客户端 --model 与服务端 served-name 必须一致，否则 vllm 404（真跑实测踩过）。
OFFDATA="${LONGBENCH_DATA:-/mock_910b/tb/golden/longcodebench_data/LQA}"
ROUNDS="${LONGBENCH_ROUNDS:-1}"
if [ -n "${OFFSPLIT}" ]; then
  LMODEL="${LONGBENCH_MODEL:-dsv4}"
else
  LMODEL="${LONGBENCH_MODEL:-glm-5}"
fi
[ -n "${LMODEL_OVERRIDE}" ] && LMODEL="${LMODEL_OVERRIDE}"
[ "${ROUNDS}" -gt 1 ] 2>/dev/null && echo "[longcode] 长稳模式：${ROUNDS} 轮连打（引擎常驻，客户端不重启）"

# ---- 1. 起 mock（P+D+proxy）后台 keeper ----
env ${SRV_ENVS} MOCK_MULTI_LOG_DIR="${OUT}/multi" \
  bash scripts/start_multi_pd.sh --n-p 1 --n-d 1 > "${OUT}/keeper.log" 2>&1 &
KEEPER=$!
echo "[longcode] keeper PID=${KEEPER}（proxy :${PROXY_PORT}）"

# ---- 2. 等 proxy + P/D 引擎双就绪（对齐 _bench_run_one.sh 的双就绪口径）----
READY_TIMEOUT="${BENCH_READY_TIMEOUT:-1200}"
engine_ready() {
  grep -q "Application startup complete" "${OUT}/multi/p0.log" 2>/dev/null \
    && grep -q "Application startup complete" "${OUT}/multi/d0.log" 2>/dev/null
}
OK=0
for _i in $(seq 1 "${READY_TIMEOUT}"); do
  POK=0; curl -sf "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1 && POK=1
  if [ "${POK}" = "1" ] && engine_ready; then OK=1; break; fi
  sleep 1
done
if [ "${OK}" != "1" ]; then
  echo "[longcode] START FAIL: proxy+P/D ${READY_TIMEOUT}s 未双就绪"
  kill -TERM "${KEEPER}" 2>/dev/null
  wait "${KEEPER}" 2>/dev/null
  exit 1
fi
echo "[longcode] proxy+P/D ready"

# ---- 3. 长稳模式：引擎常驻，客户端连打 ROUNDS 轮（每轮独立 result/log；server 错误由 §5 统一按全程日志判，避免多轮累计重复计数）----
#   官方模式：--official <split> --data-dir <LQA>（每样本判据 target 按本地估计，target-tokens 仅载荷等价用）
R_PASS=0; R_FAIL=0
OFFARGS=()
if [ -n "${OFFSPLIT}" ]; then
  OFFARGS=(--official "${OFFSPLIT}" --data-dir "${OFFDATA}")
fi
for rnd in $(seq 1 "${ROUNDS}"); do
  echo "[longcode] round ${rnd}/${ROUNDS} 开始"
  env -u MOCK_AUTOLOAD -u PYTHONPATH timeout 1800 python3 \
    /mock_910b/mock_packages/bench/longcode_client.py \
    --base-url "http://127.0.0.1:${PROXY_PORT}" \
    --model "${LMODEL}" \
    --num-prompts "${NUM}" --target-tokens "${TARGET}" \
    --output-len "${OUTLEN}" --max-concurrency "${CONC}" \
    --corpus-dir "${CORPUS}" "${OFFARGS[@]}" \
    --out "${OUT}/longcode_result_${rnd}.json" \
    > "${OUT}/longcode_client_${rnd}.log" 2>&1
  CRC=$?
  if [ "${CRC}" = "0" ] && grep -q "\[longcode] PASS" "${OUT}/longcode_client_${rnd}.log" 2>/dev/null; then
    R_PASS=$((R_PASS+1)); echo "[longcode] round ${rnd} PASS（RC=0）"
  else
    R_FAIL=$((R_FAIL+1)); [ "${CRC}" = "124" ] && echo "[longcode] round ${rnd} 触发客户端 1800s 超时" || true
    echo "[longcode] round ${rnd} FAIL（RC=${CRC}）"
  fi
done
# 最终汇总：取最后一轮的 result 作主结果；server 错误统一由 §5 按全程日志判（多轮日志累计=全程错误）
cp -f "${OUT}/longcode_result_${ROUNDS}.json" "${OUT}/longcode_result.json" 2>/dev/null || true
[ -f "${OUT}/longcode_client_${ROUNDS}.log" ] && cp -f "${OUT}/longcode_client_${ROUNDS}.log" "${OUT}/longcode_client.log" 2>/dev/null || true
echo "[longcode] 长稳汇总：rounds=${ROUNDS} pass=${R_PASS} fail=${R_FAIL}（server_errors 由 §5 统一判）"
CRC=0
[ "${R_FAIL}" = "0" ] || CRC=1

# ---- 4. 收尾 ----
kill -TERM "${KEEPER}" 2>/dev/null
for _j in $(seq 1 30); do kill -0 "${KEEPER}" 2>/dev/null || break; sleep 1; done
kill -KILL "${KEEPER}" 2>/dev/null
wait "${KEEPER}" 2>/dev/null

# ---- 5. 解析客户端汇总作判据 ----
LOG_ALL=$(grep -hE 'Traceback|RuntimeError|ValidationError|out of memory|OOM Killed' \
          "${OUT}"/multi/p0.log "${OUT}"/multi/d0.log "${OUT}"/multi/proxy.log 2>/dev/null)
# ★同 _bench_run_one.sh：排除已知 teardown 伪影 EngineDeadError（请求已正常返回后关引擎的断流上报，非崩溃）
if [ -z "${LOG_ALL}" ]; then
  SER_ERR=0; SER_ART=0
else
  # ★同 _bench_run_one.sh
  SER_ERR="$(printf '%s\n' "${LOG_ALL}" | grep -cvE 'EngineDeadError|output_handler|get_output_async|_format_exception|async_llm\.py|engine client stopped|Application shutdown|generator didn.t yield|is terminated')"
  SER_ART="$(printf '%s\n' "${LOG_ALL}" | grep -cE 'EngineDeadError|output_handler|get_output_async|_format_exception|async_llm\.py|engine client stopped|Application shutdown|generator didn.t yield|is terminated')"
fi
# client 汇总行（最后一行 PASS/FAIL 描述）；明细在 longcode_result.json
CLIENT_PASS="$(grep -E '^\[longcode\] (PASS|FAIL)' "${OUT}/longcode_client.log" | tail -1)"
# 长稳整体判定：R_FAIL==0（每轮客户端全 PASS）且 SER_ERR==0（全程日志无 server 错误）
if [ "${R_FAIL}" != "0" ] || [ "${SER_ERR}" != "0" ]; then
  overall="[longcode] FAIL rounds_pass=${R_PASS}/${ROUNDS} server_errors=${SER_ERR}"
  [ "${R_FAIL}" = "0" ] || overall="${overall} client_fail=${R_FAIL}"
  CLIENT_PASS="${overall}"
  CRC=1
else
  CLIENT_PASS="[longcode] PASS rounds=${R_PASS}/${ROUNDS} server_errors=${SER_ERR}"
fi

SUMMARY="$(printf 'client_rc=%s\nserver_errors=%s\nteardown_artifacts=%s\nclient_verdict=%s\nnum_prompts=%s\ntarget_tokens=%s\nofficial_split=%s\n' \
  "${CRC}" "${SER_ERR:-0}" "${SER_ART:-0}" "${CLIENT_PASS:-<none>}" "${NUM}" "${TARGET}" "${OFFSPLIT:-<none>}")"
echo "=====LONGCODE_SUMMARY====="
echo "${SUMMARY}"
echo "=====LONGCODE_SUMMARY_END====="
printf '%s\n' "${SUMMARY}" > "${OUT}/longcode_summary.txt"
