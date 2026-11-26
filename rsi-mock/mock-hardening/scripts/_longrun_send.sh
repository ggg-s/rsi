#!/bin/bash
# 常驻引擎上的 longcode 打流器（经 SMG 18000 入口分发到 1:1 内部 P/D）。
#   · 不拉起/不杀掉引擎 —— 前提：`_longrun_up.sh` 已把 P/D/SMG 常驻拉起。
#   · 按 wall-clock 时长门（LONGBENCH_DURATION=43200 = 12h）连打；
#   · 每轮探测引擎存活（SMG /health + P/D /v1/models）：崩溃即**停止打流**并如实 FAIL
#     （不自动重启掩盖 —— 主人意图「崩溃=提前发现问题」）。
#   · 到点自然结束，**不 teardown 引擎** ⟹ 主人随时可再起一轮续打 / curl SMG 手测。
#
# 用法（容器内）:
#   bash _longrun_send.sh <out-dir> [duration_sec]
#     out-dir     与 _longrun_up.sh 同一目录（读 up.summary 定位入口；产物写 <out>/send/）
#     duration_sec 默认 ${LONGBENCH_DURATION:-43200}（12h）；smoke 用 60
#   env 覆盖：LONGBENCH_NUM / LONGBENCH_TARGET / LONGBENCH_OUTLEN / LONGBENCH_CONC /
#            LONGBENCH_OFFICIAL / LONGBENCH_DATA / LONGBENCH_CORPUS / LONGBENCH_MODEL
# 产物:
#   <out>/send/round_<n>.json / round_<n>.log   每轮明细
#   <out>/send/send_summary.txt  汇总（rounds / duration / pass / fail / crash）
set -uo pipefail

OUT="${1:-/mock_910b/_longrun}"
DUR="${2:-${LONGBENCH_DURATION:-43200}}"
[ -f "${OUT}/up.summary" ] || { echo "[longrun-send] FAIL：未找到 ${OUT}/up.summary（先跑 _longrun_up.sh）"; exit 2; }
eval "$(grep -E '^(ENTRY|P_PORT|D_PORT|SMG_PORT)=' "${OUT}/up.summary")"
SMG_PORT="${SMG_PORT:-18000}"; P_PORT="${P_PORT:-19200}"; D_PORT="${D_PORT:-19201}"
mkdir -p "${OUT}/send"

NUM="${LONGBENCH_NUM:-4}"
TARGET="${LONGBENCH_TARGET:-700}"
OUTLEN="${LONGBENCH_OUTLEN:-8}"
CONC="${LONGBENCH_CONC:-1}"          # SMG 小引擎：默认串行（#517 并发挤占 5xx）
CORPUS="${LONGBENCH_CORPUS:-/mock_910b}"
OFFDATA="${LONGBENCH_DATA:-/mock_910b/tb/golden/longcodebench_data/LQA}"
OFFSPLIT="${LONGBENCH_OFFICIAL:-32K}"
LMODEL="${LONGBENCH_MODEL:-glm-5}"
[ "${CONC}" -gt 2 ] && echo "[longrun-send] ⚠ concurrency=${CONC}>2：SMG 小引擎可能 5xx（#517），建议 1~2"

OFFARGS=()
if [ -n "${OFFSPLIT}" ]; then OFFARGS=(--official "${OFFSPLIT}" --data-dir "${OFFDATA}"); fi

# 引擎存活探针：SMG /health = 网关自身；P/D /v1/models = 后端活着
engine_alive() {
  curl -sf "http://127.0.0.1:${SMG_PORT}/health" >/dev/null 2>&1 \
    && curl -sf "http://127.0.0.1:${P_PORT}/v1/models" >/dev/null 2>&1 \
    && curl -sf "http://127.0.0.1:${D_PORT}/v1/models" >/dev/null 2>&1
}

T0=$(date +%s)
T_END=$((T0 + DUR))
R_PASS=0; R_FAIL=0; R_CRASH=0; ROUND=0; CRASH_REASON=""
echo "[longrun-send] 开始打流（SMG :${SMG_PORT} → P:${P_PORT}/D:${D_PORT}）duration=${DUR}s 官方=${OFFSPLIT:-载荷等价} conc=${CONC} model=${LMODEL}"
echo "[longrun-send] 到点 ${T_END}；引擎常驻，结束后不 teardown（主人可随时续打/手测）"

while [ "$(date +%s)" -lt "${T_END}" ]; do
  ROUND=$((ROUND+1))
  # ---- 崩溃探测：每轮开打前先探一次（上一轮到本轮之间引擎若死，这里暴露）----
  if ! engine_alive; then
    R_CRASH=1; CRASH_REASON="round ${ROUND} 前引擎探活失败（SMG=${SMG_PORT} 或 P=${P_PORT} 或 D=${D_PORT} 不可达）"
    echo "[longrun-send] ★CRASH：${CRASH_REASON} ⟹ 停止打流，如实 FAIL（不自动重启）"
    break
  fi
  echo "[longrun-send] round ${ROUND} 开始（剩余 $((T_END - $(date +%s)))s）"
  env -u MOCK_AUTOLOAD -u PYTHONPATH timeout 1800 python3 \
    /mock_910b/mock_packages/bench/longcode_client.py \
    --base-url "http://127.0.0.1:${SMG_PORT}" \
    --model "${LMODEL}" \
    --num-prompts "${NUM}" --target-tokens "${TARGET}" \
    --output-len "${OUTLEN}" --max-concurrency "${CONC}" \
    --corpus-dir "${CORPUS}" "${OFFARGS[@]}" \
    --out "${OUT}/send/round_${ROUND}.json" \
    > "${OUT}/send/round_${ROUND}.log" 2>&1
  CRC=$?
  if [ "${CRC}" = "0" ] && grep -q "\[longcode] PASS" "${OUT}/send/round_${ROUND}.log" 2>/dev/null; then
    R_PASS=$((R_PASS+1)); echo "[longrun-send] round ${ROUND} PASS"
  else
    R_FAIL=$((R_FAIL+1)); echo "[longrun-send] round ${ROUND} FAIL（RC=${CRC}）"
    # ★客户端失败可能 = 引擎崩了（而非请求本身）⟹ 立即探存活确认归属
    if ! engine_alive; then
      R_CRASH=1; CRASH_REASON="round ${ROUND} 客户端失败(RC=${CRC}) + 引擎探活不通 ⟹ 判定引擎崩溃"
      echo "[longrun-send] ★CRASH：${CRASH_REASON} ⟹ 停止打流"
      break
    fi
  fi
done

T1=$(date +%s)
ACTUAL=$((T1 - T0))
# 崩溃时保留最后日志尾部备用（不 cp 假 PASS）
cp -f "${OUT}/send/round_${ROUND}.json" "${OUT}/send/last_round.json" 2>/dev/null || true
if [ "${R_CRASH}" = "1" ]; then
  VERDICT="[longrun-send] FAIL（引擎崩溃，round=${ROUND} crash=${CRASH_REASON}）"
  CRC=1
else
  VERDICT="[longrun-send] PASS duration=${ACTUAL}s rounds=${ROUND} pass=${R_PASS} fail=${R_FAIL}"
  CRC=0; [ "${R_FAIL}" = "0" ] || CRC=1
fi
echo "=====LONGRUN_SEND_SUMMARY====="
printf 'verdict=%s\n' "${VERDICT}"
printf 'duration_sec=%s\n' "${ACTUAL}"
printf 'rounds=%s\n' "${ROUND}"
printf 'pass=%s\n' "${R_PASS}"
printf 'fail=%s\n' "${R_FAIL}"
printf 'crash=%s\n' "${R_CRASH}"
printf 'crash_reason=%s\n' "${CRASH_REASON:-<none>}"
printf 'engine_still_up=%s\n' "$(engine_alive && echo yes || echo NO)"
echo "=====LONGRUN_SEND_SUMMARY_END====="
{ printf 'verdict=%s\n' "${VERDICT}"
  printf 'duration_sec=%s\n' "${ACTUAL}"
  printf 'rounds=%s\n' "${ROUND}"
  printf 'pass=%s\n' "${R_PASS}"
  printf 'fail=%s\n' "${R_FAIL}"
  printf 'crash=%s\n' "${R_CRASH}"
  printf 'crash_reason=%s\n' "${CRASH_REASON:-<none>}"
  printf 'engine_still_up=%s\n' "$(engine_alive && echo yes || echo NO)"
} > "${OUT}/send/send_summary.txt"
echo "[longrun-send] 结束（未 teardown 引擎；引擎仍存活可续打）"
exit "${CRC}"
