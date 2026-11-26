#!/bin/bash
# Host-side (166): poll /health inside the container until ready or timeout.
set -uo pipefail
NAME=${NAME:-e2e_srv}
DEADLINE=$(( $(date +%s) + ${WAIT_SECS:-480} ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  code=$(docker exec "$NAME" curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:18080/health 2>/dev/null || true)
  if [ "$code" = "200" ]; then echo "READY after $(( $(date +%s) - (DEADLINE-${WAIT_SECS:-480}) ))s"; exit 0; fi
  if ! docker ps --filter name="$NAME" --format '{{.ID}}' | grep -q .; then echo "DEAD container lost"; exit 2; fi
  sleep 5
done
echo "TIMEOUT waiting for health"
docker logs --tail 30 "$NAME" 2>&1 || true
exit 3
