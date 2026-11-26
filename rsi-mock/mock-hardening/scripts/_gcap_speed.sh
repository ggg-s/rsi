#!/bin/bash
# 容器侧 decode 图化测速 runner（MOCK_DECODE_GRAPH 0/1 对照）。
# 用法: sh /mock_910b/scripts/_gcap_speed.sh <0|1> [max_tokens]
# 修正（2026-10-30）：① model 名必须 = served_model_name=['dsv4']（用 dsv4-w8a8 会 404）；
#   ② ready 判断 = 日志 "Application startup complete" 或 /health 200；
#   ③ 干净端口避开 192xx 遗留。
set -u
G="${1:-0}"
MT="${2:-40}"
export MOCK_DECODE_GRAPH="${G}"
export MOCK_TP_SIZE=2   # Flash Comm v1 需 tp_size>1
export MOCK_MAX_MODEL_LEN=2048
export MOCK_AUTOLOAD=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
UNIFIED_PORT="${UNIFIED_PORT:-19311}"
PROXY_PORT="${PROXY_PORT:-19312}"
export UNIFIED_PORT PROXY_PORT

cd /mock_910b
LOG=/tmp/gcap_${G}.log
: > ${LOG}
echo "[gcap] G=${G} starting unified port=${UNIFIED_PORT} ..." | tee ${LOG}

nohup bash scripts/start_unified.sh > ${LOG}.out 2>&1 &
SRV=$!

READY=0
for i in $(seq 1 300); do
  us=""
  if grep -q "Application startup complete" ${LOG}.out 2>/dev/null; then READY=1; break; fi
  us=$(curl -sf -o /dev/null -w "%{http_code}" "http://127.0.0.1:${UNIFIED_PORT}/health" 2>/dev/null || true)
  if [ "${us}" = "200" ]; then READY=1; break; fi
  if ! kill -0 ${SRV} 2>/dev/null; then echo "[gcap] server died"; tail -30 ${LOG}.out; exit 1; fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then echo "[gcap] NOT ready in 600s"; tail -30 ${LOG}.out; exit 2; fi
echo "[gcap] server ready, sending 1 completion max_tokens=${MT}..."

START=$(date +%s%3N)
RESP=$(curl -s --max-time 900 "http://127.0.0.1:${UNIFIED_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"dsv4\",\"prompt\":\"The capital of France is\",\"max_tokens\":${MT},\"temperature\":0}")
END=$(date +%s%3N)
ELAPSED_MS=$((END-START))

echo "[gcap] G=${G} elapsed_ms=${ELAPSED_MS} resp_head=$(echo "${RESP}" | head -c 120)"
echo "${RESP}" | python3 -c "import sys,json;
try:
    d=json.load(sys.stdin)
    u=d.get('usage',{})
    pt=u.get('prompt_tokens',0); ct=u.get('completion_tokens',0)
    total=u.get('total_tokens',0)
    tok_s = (ct*1000.0/int(${ELAPSED_MS})) if int(${ELAPSED_MS})>0 else 0.0
    print(f'[gcap] G=${G} tokens pt={pt} ct={ct} total={total} elapsed_ms=${ELAPSED_MS} => {tok_s:.2f} tok/s')
except Exception as e:
    print('[gcap] parse_fail', e); print('RAW', '${RESP}'[:500])
"
echo "[gcap] shutting down (TERM)..."
kill -TERM "${SRV}" 2>/dev/null
sleep 3
kill -9 "${SRV}" 2>/dev/null
echo "[gcap] done"
