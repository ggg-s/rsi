#!/bin/bash
# Host-side (166): one full case = fresh server -> wait health -> HTTP driver -> stop.
# Usage: run_case.sh <case_mode> [serve env overrides...]
set -uo pipefail
CASE=${1:?case mode required}
shift || true
export TAG="${TAG:-case_${CASE}}"
export E2E_PROBE=1
export GPU_BLOCKS_OVERRIDE="${GPU_BLOCKS_OVERRIDE:-}"
export MOCK_NPU_MEM_GB="${MOCK_NPU_MEM_GB:-16}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
export MAX_BATCHED="${MAX_BATCHED:-2048}"
export MAX_SEQS="${MAX_SEQS:-8}"
export KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-2}"

E=${E2E_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
export E2E_ROOT="$E"
LOGDIR="$E/logs"
mkdir -p "$LOGDIR"
rm -f "$LOGDIR/probe.jsonl" "$LOGDIR/case_${CASE}.jsonl"

bash "$E/scripts/stop_server.sh" >/dev/null 2>&1
bash "$E/scripts/start_server.sh"
WAIT_SECS=${WAIT_SECS:-420} bash "$E/scripts/wait_ready.sh"
READY=$?
if [ "$READY" -ne 0 ]; then
  echo "CASE ${CASE}: server not ready (rc=${READY})"
  exit 3
fi

docker exec -e MODE="$CASE" -e PORT=18080 -e FILLERS="${FILLERS:-8}" \
  -e A_LEN="${A_LEN:-512}" -e FILLER_LEN="${FILLER_LEN:-384}" \
  -e B_EXTRA="${B_EXTRA:-1024}" \
  -e CASE_OUT="/work/logs/case_${CASE}.jsonl" \
  e2e_srv python3 /work/cases/driver.py
RC=$?

echo "=== serve log markers (case ${CASE}) ==="
grep -nE "IndexError|Traceback|EngineCore|RuntimeError|Engine.*failed|ERROR" "$LOGDIR/${TAG}.log" | tail -20 || true

echo "=== probe tail ==="
tail -5 "$LOGDIR/probe.jsonl" 2>/dev/null || true

# Preserve this run's streams under the tag (two runs share MODE, not TAG).
cp -f "$LOGDIR/probe.jsonl" "$LOGDIR/probe_${TAG}.jsonl" 2>/dev/null || true
cp -f "$LOGDIR/case_${CASE}.jsonl" "$LOGDIR/case_${TAG}.jsonl" 2>/dev/null || true

bash "$E/scripts/stop_server.sh" >/dev/null 2>&1
echo "CASE ${CASE}: driver_rc=${RC}"
exit "$RC"
