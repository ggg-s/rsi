#!/bin/bash
# Host-side (166): health probe via docker exec (loopback inside container).
set -uo pipefail
NAME=${NAME:-e2e_srv}
docker exec "$NAME" curl -s -o /dev/null -w "health=%{http_code}\n" --max-time 3 http://127.0.0.1:18080/health 2>&1 || echo "health=dead"
docker ps --filter name="$NAME" --format '{{.ID}} {{.Status}}'
