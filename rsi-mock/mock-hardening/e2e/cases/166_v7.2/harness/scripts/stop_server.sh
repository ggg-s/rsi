#!/bin/bash
# Host-side (166): graceful stop (SIGTERM) of the mock server container.
set -uo pipefail
NAME=${NAME:-e2e_srv}
# uvicorn's API server can wait indefinitely for keep-alive connections to
# close, so bound the graceful stop and then force-remove.
timeout 20 docker stop -t 8 "$NAME" >/dev/null 2>&1 || true
docker kill "$NAME" >/dev/null 2>&1 || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "stopped $NAME"
