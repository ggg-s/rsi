#!/bin/bash
# Host-side (166): graceful stop of our own container only.
# TERM only (docker stop -t 20); never SIGKILL/kill -9 by hand.
set -uo pipefail
NAME=${NAME:-e2e_holdout_r9}
if docker ps --filter "name=^/${NAME}$" --format '{{.ID}}' | grep -q .; then
  timeout 40 docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
fi
if docker ps -a --filter "name=^/${NAME}$" --format '{{.ID}}' | grep -q .; then
  docker rm "$NAME" >/dev/null 2>&1 || true
fi
echo "stopped $NAME"
