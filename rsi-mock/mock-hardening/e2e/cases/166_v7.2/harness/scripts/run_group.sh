#!/bin/bash
# Host-side (166): one fresh server for a group of cases; runs modes in order.
# Usage: run_group.sh <group_tag> <mode> [mode...]
set -uo pipefail
GROUP=${1:?group tag required}
shift
MODES=("$@")
# Self-derive the work dir (this harness directory is mounted at /work).
E=${E2E_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
export TAG="group_${GROUP}"
export E2E_PROBE=1
export HTTP_TIMEOUT="${HTTP_TIMEOUT:-900}"

rm -f "$E/logs/probe.jsonl" "$E/logs/env.jsonl"
for m in "${MODES[@]}"; do rm -f "$E/logs/case_${m}.jsonl"; done

bash "$E/scripts/stop_server.sh" >/dev/null 2>&1
bash "$E/scripts/start_server.sh"
if ! WAIT_SECS="${WAIT_SECS:-420}" bash "$E/scripts/wait_ready.sh"; then
  echo "GROUP $GROUP: server not ready"
  exit 3
fi

for m in "${MODES[@]}"; do
  echo "########## MODE $m ##########"
  docker exec -e MODE="$m" -e PORT=18080 -e HTTP_TIMEOUT="$HTTP_TIMEOUT" \
    -e FILLERS="${FILLERS:-3}" -e A_LEN="${A_LEN:-512}" -e FILLER_LEN="${FILLER_LEN:-384}" \
    -e B_EXTRA="${B_EXTRA:-1024}" \
    -e CASE_OUT="/work/logs/case_${m}.jsonl" \
    e2e_srv python3 /work/cases/driver.py
  sleep 1
  if ! docker ps --filter name=e2e_srv -q | grep -q .; then
    echo "SERVER_DIED after mode ${m}"
    break
  fi
done

echo "=== serve log markers (group ${GROUP}) ==="
grep -nE "IndexError|Traceback|EngineCore|RuntimeError|Engine.*failed" "$E/logs/${TAG}.log" | tail -25 || true

bash "$E/scripts/stop_server.sh" >/dev/null 2>&1
# Preserve this group's probe stream before the next group truncates it.
cp -f "$E/logs/probe.jsonl" "$E/logs/probe_${TAG}.jsonl" 2>/dev/null || true
cp -f "$E/logs/env.jsonl" "$E/logs/env_${TAG}.jsonl" 2>/dev/null || true
echo "GROUP $GROUP done"
