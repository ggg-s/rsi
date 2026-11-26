#!/bin/bash
# 常驻拉起 1:1 C48-SMG + SMG 网关（P/D + SMG 都不退出，可随时测试/续打）。
# 用法（容器内）:
#   bash _longrun_up.sh [out-dir] [cleanup-first(0|1)]
#     out-dir  产物/日志落点（默认 /mock_910b/_longrun）
#     env 覆盖：MOCK_DP_SIZE_P / MOCK_DP_SIZE_D / P_PORT / D_PORT / SMG_PORT
#              MOCK_PP_SIZE / MOCK_PP_LAYER_PARTITION / MOCK_TP_SIZE / MOCK_KV_CONNECTOR ...
# 产物:
#   <out>/p.pid <out>/d.pid <out>/smg.pid  PID 文件（第二行=调度器进程；stop 用 PID 文件）
#   <out>/p.log <out>/d.log <out>/smg.log
#   <out>/up.ready = 1  ⟹ P/D/SMG 三就绪（含 SMG 两侧 load monitor 激活，规避 #517 竞态）
#   <out>/up.summary  列出三进程状态
set -uo pipefail

OUT="${1:-/mock_910b/_longrun}"
CLEAN_FIRST="${2:-1}"
mkdir -p "${OUT}"
if [ "${CLEAN_FIRST}" = "1" ]; then
  bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
  # ★_glm_cleanup.sh 不碰 smg launch；残留 SMG 会占 18000/29000 ⟹ 启动前按 PID 清理一次
  #   （此后绝不再清，防误杀自己刚拉起的 SMG —— 2026-10-27 实测自噬 bug）
  for p in $(ps -eo pid,cmd | grep -E "\[smg::router\]|smg-venv-112/bin/smg" | grep -v grep | awk '{print $1}'); do
    kill -9 "$p" 2>/dev/null
  done
  sleep 2
fi

P_PORT="${P_PORT:-19200}"
D_PORT="${D_PORT:-19201}"
SMG_PORT="${SMG_PORT:-18000}"
# SMG 指标端口：默认 29000 会被残留 SMG 占用（bind 失败）；显式独立端口防冲突
PROM_PORT="${PROM_PORT:-29019}"
# 默认 = 1:1（C48-SMG 真实拓扑：P4/D16；可 env 覆盖成减半 P2/D8 调试）
MOCK_DP_SIZE_P="${MOCK_DP_SIZE_P:-4}"
MOCK_DP_SIZE_D="${MOCK_DP_SIZE_D:-16}"
export MOCK_DP_SIZE_P MOCK_DP_SIZE_D MOCK_KV_CONNECTOR="${MOCK_KV_CONNECTOR:-c48smg}"
export MOCK_SERVED_MODEL_NAME="${MOCK_SERVED_MODEL_NAME:-glm-5}"
export MOCK_FAST_WEIGHT_LOAD="${MOCK_FAST_WEIGHT_LOAD:-1}"

rm -f "${OUT}/up.ready"
echo "[longrun-up] out=${OUT} 1:1（P dp=${MOCK_DP_SIZE_P} × PP${MOCK_PP_SIZE:-4} × TP${MOCK_TP_SIZE:-2} | D dp=${MOCK_DP_SIZE_D} × TP${MOCK_TP_SIZE:-2}） SMG :${SMG_PORT}"

# ---- P + D 常驻（setsid 脱离会话，docker exec 前台退出后不 SIGHUP；PID 首行=调度器）----
setsid bash /mock_910b/scripts/start_prefiller.sh > "${OUT}/p.log" 2>&1 < /dev/null &
echo $! > "${OUT}/p.pid"
setsid bash /mock_910b/scripts/start_decoder.sh  > "${OUT}/d.log" 2>&1 < /dev/null &
echo $! > "${OUT}/d.pid"

# ---- SMG 常驻（真身 1.12.0，注册 P/D 各 1 API 入口）----
setsid /root/smg-venv-112/bin/smg launch --host 127.0.0.1 --port "${SMG_PORT}" \
  --prometheus-port "${PROM_PORT}" \
  --pd-disaggregation --backend vllm-ascend \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 0.3 --balance-abs-threshold 64 --balance-rel-threshold 1.5 \
  --prefill "http://127.0.0.1:${P_PORT}" --decode "http://127.0.0.1:${D_PORT}" \
  > "${OUT}/smg.log" 2>&1 < /dev/null &
echo $! > "${OUT}/smg.pid"

# ---- 就绪门（对齐 e2e SMG 分支：/v1/models + SMG /health + 两侧 load monitor）----
RDY_TIMEOUT="${LONGRUN_READY_TIMEOUT:-1800}"
http_ok() { curl -sf "http://127.0.0.1:$1/$2" >/dev/null 2>&1; }
rdy=0
for _i in $(seq 1 "${RDY_TIMEOUT}"); do
  if http_ok "${P_PORT}" "v1/models" && http_ok "${D_PORT}" "v1/models" \
     && http_ok "${SMG_PORT}" "health" \
     && grep -q "Starting load monitor for group glm-5:decode:http" "${OUT}/smg.log" 2>/dev/null \
     && grep -q "Starting load monitor for group glm-5:prefill:http" "${OUT}/smg.log" 2>/dev/null; then
    rdy=1; break
  fi
  sleep 1
done
if [ "${rdy}" != "1" ]; then
  echo "[longrun-up] FAIL：${RDY_TIMEOUT}s 内未三就绪（P/D/SMG/两侧 monitor）"
  tail -15 "${OUT}/p.log" 2>/dev/null
  tail -15 "${OUT}/d.log" 2>/dev/null
  tail -15 "${OUT}/smg.log" 2>/dev/null
  exit 1
fi
echo 1 > "${OUT}/up.ready"
echo "[longrun-up] OK：P/D/SMG 常驻就绪（入口 http://127.0.0.1:${SMG_PORT}）"
{
  echo "P_PID=$(cat "${OUT}/p.pid")  P_PORT=${P_PORT}"
  echo "D_PID=$(cat "${OUT}/d.pid")  D_PORT=${D_PORT}"
  echo "SMG_PID=$(cat "${OUT}/smg.pid")  SMG_PORT=${SMG_PORT}"
  echo "ENTRY=http://127.0.0.1:${SMG_PORT}/v1/chat/completions"
  echo "model=${MOCK_SERVED_MODEL_NAME}"
} > "${OUT}/up.summary"
cat "${OUT}/up.summary"
