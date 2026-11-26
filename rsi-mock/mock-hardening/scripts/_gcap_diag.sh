#!/bin/bash
# 容器侧 decode 图化端点诊断：起 unified(G=1) → 三端点实测 → TERM 收尾。
# 用法: sh /mock_910b/scripts/_gcap_diag.sh [max_tokens]
set -u
MT="${1:-40}"
export MOCK_DECODE_GRAPH=1
export MOCK_TP_SIZE=2
export MOCK_MAX_MODEL_LEN=2048
export MOCK_AUTOLOAD=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MOCK_DECODE_GRAPH=1
UNIFIED_PORT="${UNIFIED_PORT:-19310}"   # 干净端口，避开 192xx 遗留
export UNIFIED_PORT

cd /mock_910b
LOG=/tmp/gcap_diag.log
: > ${LOG}
nohup bash scripts/start_unified.sh > ${LOG}.out 2>&1 &
SRV=$!
echo "[diag] starting unified G=1 port=${UNIFIED_PORT} ..." | tee ${LOG}

# 等 Application startup complete（或 health 200）
READY=0
for i in $(seq 1 300); do
  if grep -q "Application startup complete" ${LOG}.out 2>/dev/null; then READY=1; break; fi
  if curl -sf "http://127.0.0.1:${UNIFIED_PORT}/health" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 ${SRV} 2>/dev/null; then echo "[diag] server died"; tail -40 ${LOG}.out; exit 1; fi
  sleep 2
done
[ "${READY}" -eq 1 ] || { echo "[diag] NOT ready in 600s"; tail -40 ${LOG}.out; exit 2; }
echo "[diag] server ready" | tee -a ${LOG}

CT="Content-Type: application/json"
echo "=== POST /v1/completions (model=dsv4) ===" | tee -a ${LOG}
curl -s -i --max-time 900 "http://127.0.0.1:${UNIFIED_PORT}/v1/completions" -H "${CT}" \
  -d "{\"model\":\"dsv4\",\"prompt\":\"The capital of France is\",\"max_tokens\":${MT},\"temperature\":0}" \
  | head -25 | tee -a ${LOG}

echo "=== POST /v1/completions (model=dsv4-w8a8) ===" | tee -a ${LOG}
curl -s -i --max-time 900 "http://127.0.0.1:${UNIFIED_PORT}/v1/completions" -H "${CT}" \
  -d "{\"model\":\"dsv4-w8a8\",\"prompt\":\"The capital of France is\",\"max_tokens\":${MT},\"temperature\":0}" \
  | head -25 | tee -a ${LOG}

echo "=== POST /v1/chat/completions (model=dsv4) ===" | tee -a ${LOG}
curl -s -i --max-time 900 "http://127.0.0.1:${UNIFIED_PORT}/v1/chat/completions" -H "${CT}" \
  -d "{\"model\":\"dsv4\",\"messages\":[{\"role\":\"user\",\"content\":\"The capital of France is\"}],\"max_tokens\":${MT},\"temperature\":0}" \
  | head -25 | tee -a ${LOG}

echo "=== GET /v1/models ===" | tee -a ${LOG}
curl -s --max-time 30 "http://127.0.0.1:${UNIFIED_PORT}/v1/models" | head -c 800 | tee -a ${LOG}
echo "" | tee -a ${LOG}

echo "[diag] shutting down..." | tee -a ${LOG}
kill -TERM "${SRV}" 2>/dev/null
sleep 3
kill -9 "${SRV}" 2>/dev/null
echo "[diag] done" | tee -a ${LOG}
