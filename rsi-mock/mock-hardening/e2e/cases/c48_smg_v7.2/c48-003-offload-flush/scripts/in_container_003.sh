#!/bin/bash
# In-container driver for C48-003: single unified vllm serve + SimpleCPUOffload.
# CPU-only, --network none. Read-only mounts; all patches live under /w.
set -uo pipefail

W=/w
CASE="${1:-glm_offload}"
TAG="${RUN_TAG:-${CASE}}"
mkdir -p "$W/evidence" "$W/logs"
export MOCK_C48_003_LOG="$W/evidence/${TAG}.jsonl"
: > "$MOCK_C48_003_LOG"
CLIENT_OUT="$W/evidence/${TAG}.client.json"
SERVER_LOG="$W/logs/${TAG}.server.log"
: > "$SERVER_LOG"

# --- case env, then shared mock environment ---
set -a
# shellcheck disable=SC1090
. "$W/cases/$CASE.env"
set +a
# shellcheck disable=SC1090
. "$W/scripts/start_common.sh"
set +e +u   # start_common enables -euo; keep the driver tolerant

# --- probe / offload env (case env already sets most) ---
export MOCK_C48_003_PROBE="${MOCK_C48_003_PROBE:-1}"
export R57_DELAY_S="${R57_DELAY_S:-0}"
export R57_HOLD_UNTIL_FLUSH="${R57_HOLD_UNTIL_FLUSH:-0}"
export R57_DRAIN_BEFORE_FLUSH="${R57_DRAIN_BEFORE_FLUSH:-0}"
export R57_DIGEST="${R57_DIGEST:-1}"
export MOCK_VALIDATE="${MOCK_VALIDATE:-0}"

echo "=== C48-003 config ==="
echo "CASE=$CASE TAG=$TAG PORT=$UNIFIED_PORT"
echo "MODEL=$MODEL_PATH TP=${TP_SIZE:-?} MAXLEN=${MOCK_MAX_MODEL_LEN:-?} MAXSEQS=${MOCK_MAX_NUM_SEQS:-?}"
echo "OFFLOAD_SIZE=${MOCK_KV_OFFLOAD_SIZE:-?}GiB KVCB=${MOCK_KV_CACHE_MEMORY_BYTES:-auto} SIMPLE=$(printenv VLLM_USE_SIMPLE_KV_OFFLOAD)"
echo "PROBE=$MOCK_C48_003_PROBE DELAY=$R57_DELAY_S HOLD=$R57_HOLD_UNTIL_FLUSH DRAIN=$R57_DRAIN_BEFORE_FLUSH DIGEST=$R57_DIGEST"

# import self-check through the same bootstrap the engine uses
python3 - <<'PY' 2>&1 | sed -n '1,20p'
import vllm, vllm_ascend
print("SELFCHECK vllm", vllm.__file__)
print("SELFCHECK ascend", vllm_ascend.__file__)
PY

# --- launch engine ---
setsid bash "$W/scripts/start_offload.sh" >> "$SERVER_LOG" 2>&1 &
SVPID=$!
echo "SERVER_PID=$SVPID"

# --- wait health (fail fast on engine init error / process death) ---
python3 "$W/wait_health.py" "$UNIFIED_PORT" 900 >> "$SERVER_LOG" 2>&1 &
HPID=$!
H=1
for _ in $(seq 1 300); do
  if ! kill -0 "$HPID" 2>/dev/null; then
    wait "$HPID"; H=$?; break
  fi
  if ! kill -0 "$SVPID" 2>/dev/null; then H=3; break; fi
  if grep -aqE "Engine core initialization failed|ValueError:|RuntimeError:|Process .* died|Traceback \(most recent" "$SERVER_LOG"; then H=4; break; fi
  sleep 3
done
kill "$HPID" 2>/dev/null
echo "HEALTH_RC=$H"
if [ "$H" -ne 0 ]; then
  echo "ENGINE FAILED TO START (rc=$H)"; tail -40 "$SERVER_LOG"
  kill -TERM -- -"$SVPID" 2>/dev/null; sleep 1; kill -KILL -- -"$SVPID" 2>/dev/null
  exit 2
fi

# --- fire workload ---
NW="${NW:-3}"
NWORDS="${NWORDS:-250}"
NTOK="${NTOK:-300}"
echo "WORKLOAD N=$NW words=$NWORDS max_tokens=$NTOK"
python3 "$W/req_many.py" "$UNIFIED_PORT" "$NW" "$NWORDS" "$NTOK" "$CLIENT_OUT" "$MOCK_SERVED_MODEL_NAME" 2>&1 | tee -a "$SERVER_LOG"
echo "CLIENT_RC=$?"

# let async store thread settle/flush before teardown
python3 - <<'PY' 2>/dev/null || true
import time; time.sleep(3)
PY

kill -TERM -- -"$SVPID" 2>/dev/null
python3 - <<'PY' 2>/dev/null || true
import time; time.sleep(2)
PY
kill -KILL -- -"$SVPID" 2>/dev/null
wait "$SVPID" 2>/dev/null

echo "=== attach proof (grep) ==="
grep -aE "SimpleCPUOffloadConnector|AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker|unique NPU KV|allocating .* CPU blocks|Detected prefix caching disabled|kv-offloading|Connector mode" "$SERVER_LOG" | head -30
echo "=== probe patch status ==="
grep -aE "c48_003_probe|worker_patched|backend_patched|manager_patched|blockpool_patched" "$SERVER_LOG" | head -10
python3 - "$MOCK_C48_003_LOG" <<'PY' 2>/dev/null || true
import json,sys
seen=set()
for line in open(sys.argv[1]):
    try:
        e=json.loads(line).get("ev")
    except Exception: continue
    if e in ("installed","worker_patched","backend_patched","manager_patched","blockpool_patched"):
        seen.add(e)
print("PATCH_EVENTS", sorted(seen))
PY
echo "=== preemption/flush probe summary ==="
python3 - "$MOCK_C48_003_LOG" <<'PY' 2>/dev/null || true
import json,sys,collections
c=collections.Counter()
for line in open(sys.argv[1]):
    try: c[json.loads(line)["ev"]]+=1
    except Exception: pass
print(dict(c))
PY
echo "IN_CONTAINER_DONE"
