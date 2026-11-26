#!/bin/bash
# R9 held-out E2E driver (runs on 166 host, controls only e2e_holdout_r9).
# One iteration = one variable set; heartbeat written at start/end (+ before
# every long step) so the poller can tell we are alive.
set -uo pipefail
E=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)}
ITER=${1:-I1}
export NAME=${NAME:-e2e_holdout_r9}
export TAG=${TAG:-r9_$ITER}
mkdir -p "$E/logs"

hb() { date +%s > "$E/HEARTBEAT"; }
hb

# Defaults: small config for a load~38 host; iteration env overrides.
export MOCK_NPU_MEM_GB=${MOCK_NPU_MEM_GB:-16}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
export MAX_BATCHED=${MAX_BATCHED:-2048}
export MAX_SEQS=${MAX_SEQS:-8}
export KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-2}
export GPU_BLOCKS_OVERRIDE=${GPU_BLOCKS_OVERRIDE-}
export E2E_PROBE=${E2E_PROBE:-0}

echo "[$(date -Is)] ITER=$ITER START env KV_OFFLOAD_GB=$KV_OFFLOAD_GB GPU_BLOCKS_OVERRIDE=$GPU_BLOCKS_OVERRIDE MAX_MODEL_LEN=$MAX_MODEL_LEN E2E_PROBE=$E2E_PROBE" >> "$E/ITERATIONS.md"

rm -f "$E/logs/r9_probe.jsonl"
bash "$E/scripts/stop_server.sh" >/dev/null 2>&1 || true
hb
bash "$E/scripts/start_server.sh" > "$E/logs/start_$ITER.txt" 2>&1
hb

WAIT_SECS=${WAIT_SECS:-540} bash "$E/scripts/wait_ready.sh" > "$E/logs/ready_$ITER.txt" 2>&1
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "[$(date -Is)] ITER=$ITER NOT_READY rc=$RC" >> "$E/ITERATIONS.md"
  docker logs "$NAME" > "$E/logs/dockerlogs_$ITER.txt" 2>&1 || true
  cp -f "$E/logs/${TAG}.log" "$E/logs/serve_$ITER.log" 2>/dev/null || true
  bash "$E/scripts/stop_server.sh" >/dev/null 2>&1 || true
  hb
  echo "NOT_READY rc=$RC"
  exit 3
fi

docker exec "$NAME" curl -s --max-time 20 http://127.0.0.1:18080/metrics > "$E/logs/metrics_$ITER.txt" 2>&1 || true
hb
docker exec "$NAME" env -u MOCK_AUTOLOAD -u PYTHONPATH python3 /work/cases/driver_r9.py > "$E/logs/driver_$ITER.jsonl" 2>&1 || true
hb
docker exec "$NAME" curl -s --max-time 20 http://127.0.0.1:18080/metrics > "$E/logs/metrics_after_$ITER.txt" 2>&1 || true

cp -f "$E/logs/${TAG}.log" "$E/logs/serve_$ITER.log" 2>/dev/null || true
docker logs "$NAME" > "$E/logs/dockerlogs_$ITER.txt" 2>&1 || true
bash "$E/scripts/stop_server.sh" >/dev/null 2>&1 || true

python3 "$E/cases/analyze_r9.py" "$ITER" > "$E/logs/summary_$ITER.txt" 2>&1 || true
echo "[$(date -Is)] ITER=$ITER END" >> "$E/ITERATIONS.md"
hb
echo "==== summary_$ITER.txt ===="
cat "$E/logs/summary_$ITER.txt"
