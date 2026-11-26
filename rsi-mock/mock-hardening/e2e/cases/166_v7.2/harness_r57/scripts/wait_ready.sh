#!/bin/bash
# Host-side (166): poll /health inside the container until ready or timeout.
set -uo pipefail
NAME=${NAME:-e2e_w2_srv}
PORT=${PORT:-18731}
WAIT=${WAIT_SECS:-480}
DEADLINE=$(( $(date +%s) + WAIT ))
MISS=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  running=$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo missing)
  if [ "$running" != "true" ]; then
    MISS=$((MISS + 1))
    # tolerate the create->start race: 6 consecutive misses (~15 s)
    if [ "$MISS" -ge 6 ]; then echo "DEAD container lost ($running)"; exit 2; fi
  else
    MISS=0
    code=$(docker exec "$NAME" curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)
    if [ "$code" = "200" ]; then echo "READY"; exit 0; fi
  fi
  sleep 2.5
done
echo "TIMEOUT waiting for health"
W=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
tail -30 "$W/logs/${TAG:-serve}.log" 2>/dev/null
exit 3
