#!/bin/bash
# 层2 客户 bench 容器侧 runner —— 被 `scripts/bench_mock.sh --bench <name|all> [--cov]` 调用（阶段2，#460）。
#
# 职责（与 `_bench_run_longcode.sh` 同构，客户端换成通用 `bench_client.py`）：
#   1. 用 `start_multi_pd.sh` 起 1P1D + proxy（keeper 保活 + trap 收尾）—— 一个引擎承载全部 bench（引擎复用）；
#   2. 等 proxy + P/D 双就绪；
#   3. 逐 bench（bench_manifest 行）：若 mini.jsonl 缺失则先 `build_mini_benches.py` 预处，
#      再跑 `bench_client.py`（SR19 判据）→ result.json；
#   4. COV_MODE=1：export coverage 采集（.coveragerc_v023 并行 + source=vllm_src/vllm_ascend），
#      全程（P/D/proxy/client）自动上报 → 收尾 merge → cov.json + cov_branch.tsv；
#   5. 汇总各 bench 判据 + P/D 日志错误数 + 覆盖规模 → summary.txt。
#
# 用法（容器内）：
#   bash _bench_run_mixed.sh <server-envs(逗号)> <out-dir> <bench-names(逗号)> [COV_MODE]
#     COV_MODE=1 时采集覆盖（默认关）。
#   env 覆盖：BENCH_READY_TIMEOUT=1200 / BATCH_SAMPLE=24 / BENCH_OUTLEN=16 / BENCH_CONC=4 /
#             MOCK_REQ_MODEL 等（server-envs 里传）。
set -uo pipefail

SRV_ENVS="${1:-}"
OUT="${2:-/mock_910b/_bench_results}"
BENCHES="${3:-}"
COV_MODE="${4:-0}"
mkdir -p "${OUT}/mixed"
cd /mock_910b || exit 99
# ★同 _bench_run_longcode.sh：只在「逗号后跟 KEY=」处切分（值内含逗号如层切表不许炸）
SRV_ENVS="$(printf '%s\n' "${SRV_ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/ \1/g')"
[ -n "${SRV_ENVS}" ] && echo "[mixed] srv-envs='${SRV_ENVS}'"
echo "[mixed] benches='${BENCHES}'; cov_mode=${COV_MODE}"

PROXY_PORT="19220"
SAMPLE="${BATCH_SAMPLE:-24}"
OUTLEN="${BENCH_OUTLEN:-16}"
CONC="${BENCH_CONC:-4}"
LMODEL="${MOCK_REQ_MODEL:-glm-5}"
COV_ROOT="/tmp/v023_glm_cov"
COV_TAG="mixed_bench"
COV_DIR="${COV_ROOT}/${COV_TAG}"

# ---- 覆盖采集（COV_MODE=1）----
if [ "${COV_MODE}" = "1" ]; then
  export COVERAGE_PROCESS_START="/mock_910b/.coveragerc_v023"
  rm -rf "${COV_DIR}"; mkdir -p "${COV_DIR}"
  export COVERAGE_FILE="${COV_DIR}/.coverage"
  echo "[mixed] coverage ON: ${COV_FILE:-${COV_DIR}/.coverage}（P/D/proxy/client 全程自动上报）"
fi

# ---- 1. 起 mock（P+D+proxy）后台 keeper ----
env ${SRV_ENVS} MOCK_MULTI_LOG_DIR="${OUT}/mixed/multi" \
  bash scripts/start_multi_pd.sh --n-p 1 --n-d 1 > "${OUT}/mixed/keeper.log" 2>&1 &
KEEPER=$!
echo "[mixed] keeper PID=${KEEPER}（proxy :${PROXY_PORT}）"

# ---- 2. 等 proxy + P/D 双就绪 ----
READY_TIMEOUT="${BENCH_READY_TIMEOUT:-1200}"
engine_ready() {
  grep -q "Application startup complete" "${OUT}/mixed/multi/p0.log" 2>/dev/null \
    && grep -q "Application startup complete" "${OUT}/mixed/multi/d0.log" 2>/dev/null
}
OK=0
for _i in $(seq 1 "${READY_TIMEOUT}"); do
  POK=0; curl -sf "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1 && POK=1
  if [ "${POK}" = "1" ] && engine_ready; then OK=1; break; fi
  sleep 1
done
if [ "${OK}" != "1" ]; then
  echo "[mixed] START FAIL: proxy+P/D ${READY_TIMEOUT}s 未双就绪"
  kill -TERM "${KEEPER}" 2>/dev/null; wait "${KEEPER}" 2>/dev/null
  exit 1
fi
echo "[mixed] proxy+P/D ready"

# ---- 3. 逐 bench 跑（客户端判据 SR19；每 bench result.json + client.log）----
B_PASS=0; B_FAIL=0
IFS=',' read -r -a BNAMES <<< "${BENCHES}"
for bn in "${BNAMES[@]}"; do
  [ -z "$bn" ] && continue
  OUTB="${OUT}/mixed/bench_${bn}"
  mkdir -p "${OUTB}"
  # 从 bench_manifest 拿 raw 形态（缺 raw 则跳过 —— bench 未下载是 manifest 数据问题，诚实记 FAIL 不是假 PASS）
  # ★2026-10-23 修复：`$1==n` 大小写不敏感（manifest 名=大写 GSM8K，--bench 传小写 gsm8k ⟹ 曾致 5 bench
  #   全被误判「mini/raw 缺失」）；用干净解释器 python 归一化匹配，规避 awk tolower 依赖
  RAW=""
  if [ -f /mock_910b/_c48smg_artifacts/risk/bench_manifest.tsv ]; then
    RAW="$(env -u MOCK_AUTOLOAD -u PYTHONPATH python3 - "$bn" <<'PYEOF'
import sys
# 名字归一化：大小写 + 连字符/下划线均视为等价（manifest 名=MMLU-Pro/ARC-C，
# --bench 传 mmlu_pro/arc_c）⟹ mmlu-pro→mmlu_pro、arc-c→arc_c 才能匹配上 data_path 目录
def norm(s):
    return s.strip().replace("-", "_").replace(" ", "_").lower()
bn = norm(sys.argv[1])
for line in open("/mock_910b/_c48smg_artifacts/risk/bench_manifest.tsv", encoding="utf-8"):
    line = line.rstrip("\n")
    if line.startswith("#") or not line.strip():
        continue
    c = line.split("\t")
    if len(c) > 3 and norm(c[0]) == bn:
        print(c[3])
        break
PYEOF
)"
  fi
  MINI=""
  [ -n "$RAW" ] && [ -f "$RAW" ] && MINI=1
  if [ -z "$MINI" ]; then
    # 尝试预处：raw 目录存在但没 mini ⟹ build_mini_benches=False 记失败（数据未下载，走默认语料不糊弄）
    if [ -n "$RAW" ] && [ -e "$RAW" ]; then
      env -u MOCK_AUTOLOAD -u PYTHONPATH python3 /mock_910b/mock_packages/bench/build_mini_benches.py \
        --bench "$bn" --raw "$RAW" --out "${OUTB}/mini.jsonl" \
        --sample "${SAMPLE}" --seed 42 > "${OUTB}/mini.log" 2>&1 && MINI=1
    fi
  else
    cp -f "$RAW" "${OUTB}/mini.jsonl" 2>/dev/null
  fi
  if [ -z "$MINI" ]; then
    B_FAIL=$((B_FAIL+1))
    echo "[mixed] bench ${bn} FAIL：mini/raw 数据缺失（$RAW）—— 须先下载到 tb/golden/<bench>/"
    continue
  fi
  env -u MOCK_AUTOLOAD -u PYTHONPATH timeout 3000 python3 /mock_910b/mock_packages/bench/bench_client.py \
    --base-url "http://127.0.0.1:${PROXY_PORT}" \
    --model "${LMODEL}" \
    --data "${OUTB}/mini.jsonl" \
    --output-len "${OUTLEN}" --max-concurrency "${CONC}" \
    --name "${bn}" --out "${OUTB}/result.json" \
    > "${OUTB}/client.log" 2>&1
  CRC=$?
  if [ "${CRC}" = "0" ] && grep -q "\[bench] PASS" "${OUTB}/client.log" 2>/dev/null; then
    B_PASS=$((B_PASS+1)); echo "[mixed] bench ${bn} PASS"
  else
    B_FAIL=$((B_FAIL+1)); echo "[mixed] bench ${bn} FAIL（RC=${CRC}）"; tail -3 "${OUTB}/client.log"
  fi
done

# ---- 4. 收尾 ----
kill -TERM "${KEEPER}" 2>/dev/null
for _j in $(seq 1 30); do kill -0 "${KEEPER}" 2>/dev/null || break; sleep 1; done
kill -KILL "${KEEPER}" 2>/dev/null
wait "${KEEPER}" 2>/dev/null

# ---- 5. 汇总：逐 bench 判据 + 全程日志错误 + 覆盖规模 ----
LOG_ALL=$(grep -hE 'Traceback|RuntimeError|ValidationError|out of memory|OOM Killed' \
          "${OUT}"/mixed/multi/p0.log "${OUT}"/mixed/multi/d0.log "${OUT}"/mixed/multi/proxy.log 2>/dev/null)
SER_ERR=0
if [ -n "${LOG_ALL}" ]; then
  SER_ERR="$(printf '%s\n' "${LOG_ALL}" | grep -cvE 'EngineDeadError|output_handler|get_output_async|_format_exception|async_llm\.py|engine client stopped|Application shutdown|generator didn.t yield|is terminated')"
fi
COV="none"
if [ "${COV_MODE}" = "1" ]; then
  ( cd "${COV_DIR}" || exit 0
    COVERAGE_FILE="${COV_DIR}/.coverage" python3 -m coverage combine >/dev/null 2>&1
    COVERAGE_FILE="${COV_DIR}/.coverage" python3 -m coverage json -o "${COV_DIR}/cov.json" >/dev/null 2>&1 )
  # ★2026-10-23 修复：COV 判定移出子 shell（原在 ( ) 内赋值 ⟹ 不外传 ⟹ summary 恒 cov=none）
  [ -f "${COV_DIR}/cov.json" ] && COV="yes"
  [ -f "${COV_DIR}/cov.json" ] && \
    python3 /mock_910b/scripts/glm_cov_branch.py --json "${COV_DIR}/cov.json" --out "${COV_DIR}/cov_branch.tsv" >/dev/null 2>&1
  cp -f "${COV_DIR}/cov.json" "${OUT}/mixed/cov.json" 2>/dev/null || true
  cp -f "${COV_DIR}/cov_branch.tsv" "${OUT}/mixed/cov_branch.tsv" 2>/dev/null || true
fi
OVERALL_CRC=0
[ "${B_FAIL}" != "0" ] && OVERALL_CRC=1
[ "${SER_ERR}" != "0" ] && OVERALL_CRC=1
echo "[mixed] 汇总：benches pass=${B_PASS}/${#BNAMES[@]} fail=${B_FAIL} server_errors=${SER_ERR} cov=${COV}"
SUMMARY="$(printf 'client_rc=%s\nbenches_pass=%s\nbenches_fail=%s\nserver_errors=%s\ncov=%s\n' \
  "${OVERALL_CRC}" "${B_PASS}" "${B_FAIL}" "${SER_ERR:-0}" "${COV}")"
echo "=====MIXED_SUMMARY====="
echo "${SUMMARY}"
echo "=====MIXED_SUMMARY_END====="
printf '%s\n' "${SUMMARY}" > "${OUT}/mixed/mixed_summary.txt"
exit "${OVERALL_CRC}"
