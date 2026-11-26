#!/bin/bash
# Runs inside a CPU-only, --network none container.
# One case = one P (prefiller) engine, two HTTP requests:
#   1) seed : prefill + save KV blocks into the (mock) AscendStore
#   2) probe: identical prompt, local prefix cache disabled, so the scheduler
#             must load the blocks from the store; selected groups are made
#             unreadable by the store leaf (MOCK_C48_STORE_FAIL_GROUPS).
set -uo pipefail

CASE="${1:?usage: in_container.sh <glm_control|dsv4_multi|dsv4_control>}"
W=/w
LOGD="$W/logs/$CASE"
mkdir -p "$LOGD"

# ---------------------------------------------------------------- common env
export MOCK_ROOT="$W"
export PYTHONPATH="/mock_hardening:$W/mock_packages:${PYTHONPATH:-}"
export MOCK_AUTOLOAD=1
export MOCK_FAST_WEIGHT_LOAD=1
export MOCK_VALIDATE=1
export MOCK_C48_PROBE=1
export MOCK_C48_PROBE_LOG="$LOGD/probe.jsonl"
# L3 sentinel test: off by default; enabled only for the DSV4 cases (writes the
# mock store's successful landing as a fixed pattern into the real kv_caches
# slot and reads it back).  Never enabled for GLM (behaviour-only control).
export MOCK_C48_SENTINEL=0
export MOCK_ASCEND_STORE_FAIL_LEDGER="$LOGD/store_fail_ledger.jsonl"
export MOCK_STORE_LEDGER="$LOGD/store_ledger.json"
export MOCK_KV_LOAD_FAILURE_POLICY=recompute
export MOCK_KV_CONNECTOR=c48smg
export MOCK_FLASHCOMM1_ENABLE=false
export MOCK_DSA_CP_ENABLE=false
export MOCK_ENABLE_PREFIX_CACHING=0
export MOCK_KV_CACHE_MEMORY_BYTES=4294967296
export MOCK_NPU_MEM_GB=64
export MOCK_GPU_MEM_UTIL=0.5
export MOCK_MAX_NUM_BATCHED_TOKENS_P=8192
export MOCK_MAX_NUM_SEQS_P=2
export MOCK_API_SERVER_COUNT=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_USE_V1=1
export P_PORT=19300
export KV_P_PORT=14300
# helper interpreters must not auto-load the mock bootstrap (stdout banner)
PYRUN="env -u MOCK_AUTOLOAD -u PYTHONPATH python3"

case "$CASE" in
  glm_control)
    export MODEL_PATH="$W/fake_weights/glm52-w4a8c8"
    export MOCK_SERVED_MODEL_NAME=glm-5
    export MOCK_TOOL_PARSER=glm47
    export MOCK_REASONING_PARSER=glm45
    export MOCK_PP_SIZE=1
    export MOCK_TP_SIZE=1
    export MOCK_MAX_MODEL_LEN=2048
    export MOCK_C48_STORE_FAIL_GROUPS=all
    NGROUPS=1
    NWORDS=200
    MODEL_TAG=glm5
    ;;
  dsv4_multi)
    export MODEL_PATH="$W/fake_weights/dsv4-w8a8"
    export MOCK_SERVED_MODEL_NAME=dsv4
    export MOCK_PP_SIZE=1
    export MOCK_TP_SIZE=1
    # AscendStore hard gate: token_len < cache_transfer_granularity (4096 for
    # DSV4 c128/x8) returns 0 before any lookup.  Prompt must exceed it.
    export MOCK_MAX_MODEL_LEN=8192
    export MOCK_KV_CACHE_MEMORY_BYTES=8589934592
    export MOCK_C48_STORE_FAIL_GROUPS=1
    export MOCK_C48_SENTINEL=1
    # Only the probe request sees the metadata-only hit; the seed stays honest.
    export MOCK_C48_STORE_FORCE_EXIST_GROUPS=all
    export MOCK_C48_FORCE_EXIST_FILE="$LOGD/force_exists"
    NGROUPS=6
    NWORDS=2500
    MODEL_TAG=dsv4
    ;;
  dsv4_control)
    # L3 control: identical DSV4 request, but the store leaf get SUCCEEDS for
    # every group (fail_groups=off) so the seeded sentinel must be present in
    # the group-1 KV slot.  Same seed/force-exist mechanics as dsv4_multi.
    export MODEL_PATH="$W/fake_weights/dsv4-w8a8"
    export MOCK_SERVED_MODEL_NAME=dsv4
    export MOCK_PP_SIZE=1
    export MOCK_TP_SIZE=1
    export MOCK_MAX_MODEL_LEN=8192
    export MOCK_KV_CACHE_MEMORY_BYTES=8589934592
    export MOCK_C48_STORE_FAIL_GROUPS=off
    export MOCK_C48_SENTINEL=1
    export MOCK_C48_STORE_FORCE_EXIST_GROUPS=all
    export MOCK_C48_FORCE_EXIST_FILE="$LOGD/force_exists"
    NGROUPS=6
    NWORDS=2500
    MODEL_TAG=dsv4
    ;;
  *)
    echo "unknown case $CASE" >&2
    exit 2
    ;;
esac

echo "[case] $CASE model=$MODEL_PATH groups>=? fail_groups=$MOCK_C48_STORE_FAIL_GROUPS" | tee "$LOGD/case.env"

# ------------------------------------------------------------- health helpers
wait_health() {
  $PYRUN "$W/wait_health.py" "$P_PORT" 1800
}

start_engine() {
  local tag="$1"
  setsid bash "$W/scripts/start_prefiller.sh" >"$LOGD/$tag.log" 2>&1 &
  echo $!
}

stop_engine() {
  local pid="$1"
  if [ -z "$pid" ]; then return 0; fi
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 2
  done
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  sleep 2
}

# ------------------------------------------------------------------- run P/D
PID=$(start_engine p)
echo "[case] engine pid=$PID"
READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[case] engine process died during startup" | tee -a "$LOGD/case.env"
    break
  fi
  if $PYRUN "$W/wait_health.py" "$P_PORT" 55 >/dev/null 2>&1; then
    READY=1
    break
  fi
done
if [ "$READY" != 1 ]; then
  echo "[case] engine failed to become ready" | tee -a "$LOGD/case.env"
  tail -80 "$LOGD/p.log" || true
  stop_engine "$PID"
  exit 3
fi
echo "[case] engine READY"

# ---- request 1: seed the store
$PYRUN "$W/req.py" "$P_PORT" "$NWORDS" "$LOGD/req1_seed.json" "$MOCK_SERVED_MODEL_NAME" | tee "$LOGD/req1_seed.summary"

# wait until every expected group has at least one key in the store ledger
for _ in $(seq 1 120); do
  if $PYRUN "$W/ledger_stats.py" "$MOCK_STORE_LEDGER" "$NGROUPS" >>"$LOGD/ledger_poll.log" 2>&1; then
    break
  fi
  sleep 2
done
$PYRUN "$W/ledger_stats.py" "$MOCK_STORE_LEDGER" "$NGROUPS" | tee "$LOGD/ledger_seeded.json" || true

# give the async save thread a moment to finish its last flush
sleep 3

# ---- request 2: identical prompt, store load must happen and fail
# The store leaf now reports the block metadata as present, while the data
# plane still has no readable blocks for the missing group(s).
touch "$MOCK_C48_FORCE_EXIST_FILE"
$PYRUN "$W/req.py" "$P_PORT" "$NWORDS" "$LOGD/req2_probe.json" "$MOCK_SERVED_MODEL_NAME" | tee "$LOGD/req2_probe.summary"

sleep 3
stop_engine "$PID"
echo "[case] engine stopped"

# ------------------------------------------------------------------- extract
grep -n "num_kv_cache_groups\|use_hybrid" "$LOGD/p.log" | head -10 > "$LOGD/groups.log" || true
grep -n "Skip invalid-block fallback" "$LOGD/p.log" > "$LOGD/skip_marker.log" || true
grep -n "Recovered from KV load failure" "$LOGD/p.log" > "$LOGD/recompute_marker.log" || true
grep -n "c48_store" "$LOGD/p.log" > "$LOGD/store_fail_marker.log" || true
grep -n "Failed to load KV blocks\|Failed to get" "$LOGD/p.log" > "$LOGD/load_fail_marker.log" || true

$PYRUN "$W/judge_case.py" "$CASE" "$LOGD" | tee "$LOGD/verdict.txt"

echo "[case] DONE"
