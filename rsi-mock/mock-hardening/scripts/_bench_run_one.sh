#!/bin/bash
# 容器侧 bench 单跑 runner —— 被 `scripts/bench_mock.sh`（宿主侧）复用。
#
# 职责（对齐外部压测工具的语义：mock vllm 暴露标准 OpenAI API，压测走 proxy）：
#   1. 用 `start_multi_pd.sh` 起 1P1D + proxy（后端保持存活，trap 收尾）——复用既有启动编排；
#   2. 等待 proxy 就绪；
#   3. 运行 vllm 内置 benchmark 客户端 `vllm bench serve`（OpenAI-compatible，压 proxy）；
#   4. 解析客户端汇总（Successful/Failed + 每条输出 token）作正确性判据；
#   5. TERM keeper 收尾（其 trap 递归清整棵进程树；★禁 kill -9 遗留 shm，见 start_multi_pd 注）。
#
# ★判据语义（SR19 诚实原则）：mock 假算子短路、无真实张量计算 ⟹ prefill 很快但
#   **decode 受结构限制**（每步采样/调度 Python 开销 + 假算子路径），压测数字**无性能参考价值**；
#   bench 在此承担的是 **行为/正确性/稳定性**判据 —— 不是 latency/throughput。
#
# 用法（容器内）:
#   bash _bench_run_one.sh <server-envs(逗号)> <bench-cfg(逗号)> <out-dir>
#     server-envs: KEY=VAL,KEY=VAL（无空格，drive 侧 ssh 拆词修复后转回空格）
#     bench-cfg:   num-prompts,input-len,output-len,request-rate,max-concurrency,model,tokenizer-path
set -uo pipefail

SRV_ENVS="${1:-}"
BENCH="${2:-}"
OUT="${3:-/mock_910b/_bench_results}"
mkdir -p "${OUT}"
cd /mock_910b || exit 99
# ★逗号是"条目"分隔；值内部可含逗号（如 MOCK_PP_LAYER_PARTITION=22,20,20,16）⟹
#   只在「逗号后跟 KEY=」处切分（naive //,/  会把层切表炸成裸词 ⟹ env: '20': No such file）。
SRV_ENVS="$(printf '%s\n' "${SRV_ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/ \1/g')"

PROXY_PORT="19220"   # start_multi_pd.sh 的 proxy 默认端口（单实例标准入口 19202 由 e2e 用）

echo "[bench] server-envs='${SRV_ENVS}' bench='${BENCH}' out='${OUT}'"

# ---- 1. 起 mock（P+D+proxy）后台 keeper ----
env ${SRV_ENVS} MOCK_MULTI_LOG_DIR="${OUT}/multi" \
  bash scripts/start_multi_pd.sh --n-p 1 --n-d 1 > "${OUT}/keeper.log" 2>&1 &
KEEPER=$!
echo "[bench] keeper PID=${KEEPER}（proxy :${PROXY_PORT}）"

# ---- 2. 等 proxy + P/D 引擎双就绪（最长 ${READY_TIMEOUT}s，默认 1200）----
# ★★三个就绪条件缺一不可：
#   (a) proxy /healthcheck 200 —— proxy（load_balance_proxy_server_example.py）**只提供
#       /healthcheck**，不实现 /v1/models（404）；= proxy 进程活着（e2e 同口径）。
#   (b) p0.log / d0.log 均出现 "Application startup complete" —— **引擎真正可服务**。
#       ★只等 proxy 会过早：P/D 启动要分 96GB offload 缓冲（数分钟），此时请求过早=500
#       （实测 2.02s 全 500 + teardown 把 `launch_core_engines.__enter__` 打断出
#       "generator didn't yield" 假崩）。e2e 同此双就绪口径。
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
  echo "[bench] START FAIL: proxy+P/D ${READY_TIMEOUT}s 未双就绪（见 ${OUT}/multi/p0.log d0.log）"
  kill -TERM "${KEEPER}" 2>/dev/null
  wait "${KEEPER}" 2>/dev/null
  exit 1
fi
echo "[bench] proxy+P/D ready"

# ---- 3. 跑 vllm 内置 benchmark 客户端（压 proxy = 外部工具口径）----
IFS=',' read -r NP IL OL RR MC BMODEL BTK <<< "${BENCH}"
: "${NP:=4}" "${IL:=48}" "${OL:=8}" "${RR:=2}" "${MC:=4}" "${BMODEL:=dsv4}"
[ -n "${BTK:-}" ] || BTK="${MODEL_PATH:-/mock_910b/fake_weights/dsv4-w8a8}"
cd /mock_910b || exit 99
MOCK_AUTOLOAD=1 timeout 1800 vllm bench serve \
  --base-url "http://127.0.0.1:${PROXY_PORT}" \
  --endpoint /v1/completions \
  --model "${BMODEL}" \
  --tokenizer "${BTK}" \
  --input-len "${IL}" --output-len "${OL}" \
  --num-prompts "${NP}" --request-rate "${RR}" \
  --max-concurrency "${MC}" \
  --save-result > "${OUT}/bench_serve.log" 2>&1
BRC=$?
echo "[bench] client RC=${BRC}"

# ---- 4. 收尾：TERM keeper（其 trap 清理整棵进程树）；兜底 SIGKILL ----
kill -TERM "${KEEPER}" 2>/dev/null
for _j in $(seq 1 30); do kill -0 "${KEEPER}" 2>/dev/null || break; sleep 1; done
kill -KILL "${KEEPER}" 2>/dev/null
wait "${KEEPER}" 2>/dev/null

# ---- 5. 解析客户端汇总作判据 ----
SUC="$(grep -E 'Successful requests:' "${OUT}/bench_serve.log" | tail -1 | grep -oE '[0-9]+' | head -1)"
FAIL="$(grep -E 'Failed requests:' "${OUT}/bench_serve.log" | tail -1 | grep -oE '[0-9]+' | head -1)"
[ -n "${SUC:-}" ] || SUC=0
[ -n "${FAIL:-}" ] || FAIL=-1
# P/D/proxy 日志错误分两桶（稳定性判据；★诚实原则，见 50-47 §2）：
#   SER_ERR = 真错误（排除已知 teardown 伪影 EngineDeadError —— TERM keeper 关引擎时
#             output_handler 断流上报的 `EngineDeadError`，请求已正常返回后发生，非崩溃，
#             见 50-46 §7.3 同型判定）；SER_ART = teardown 伪影计数（不判 FAIL 但可见）。
LOG_ALL=$(grep -hE 'Traceback|RuntimeError|ValidationError|out of memory|OOM Killed' \
          "${OUT}"/multi/p0.log "${OUT}"/multi/d0.log "${OUT}"/multi/proxy.log 2>/dev/null)
if [ -z "${LOG_ALL}" ]; then
  SER_ERR=0; SER_ART=0
else
  # ★空日志保护：printf 空串会给一个空行，grep -cvE 会误数为 1 ⟹ 先判空。
  # ★排除整个"关引擎 shutdown 窗口"输出：TERM keeper 时 engine core 退出 ⟹
  #   `output_handler → engine_core.get_output_async → EngineDeadError`（请求已正常返回
  #   后发生，非崩溃，50-46 §7.3 同型）；含 Traceback 启动行 async_llm.py:704。
  SER_ERR="$(printf '%s\n' "${LOG_ALL}" | grep -cvE 'EngineDeadError|output_handler|get_output_async|_format_exception|async_llm\.py|engine client stopped|Application shutdown|generator didn.t yield|is terminated')"
  SER_ART="$(printf '%s\n' "${LOG_ALL}" | grep -cE 'EngineDeadError|output_handler|get_output_async|_format_exception|async_llm\.py|engine client stopped|Application shutdown|generator didn.t yield|is terminated')"
fi

SUMMARY="$(printf 'bench_rc=%s\nsuccessful=%s\nfailed=%s\nnum_prompts=%s\nexpected_success=%s\nserver_errors=%s\nteardown_artifacts=%s\n' \
  "${BRC}" "${SUC:-0}" "${FAIL:--1}" "${NP}" "${NP}" "${SER_ERR:-0}" "${SER_ART:-0}")"
echo "=====BENCH_SUMMARY====="
echo "${SUMMARY}"
echo "=====BENCH_SUMMARY_END====="
printf '%s\n' "${SUMMARY}" > "${OUT}/summary.txt"
