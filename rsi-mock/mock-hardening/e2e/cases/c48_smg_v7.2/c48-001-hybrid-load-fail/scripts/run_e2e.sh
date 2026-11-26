#!/bin/bash
# Host-side driver: run each case in a fresh CPU-only, --network none container.
# 199 only; never touches running containers / NPU.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
LOCAL_WS="${LOCAL_WS:-$HERE}"
REMOTE_WS=/root/c48_e2e_w3
IMAGE=sangfor-vllm-ascend-glm5.2:v0.23.1
CASES="${CASES:-glm_control dsv4_multi dsv4_control}"
RC=0

mkdir -p "$REMOTE_WS/logs"

for CASE in $CASES; do
  echo "===== CASE $CASE ====="
  NAME="c48e2e_${CASE}_$$"
  docker run --rm --network none --name "$NAME" \
    --shm-size=32g --memory=300g --cpus=32 \
    -v "$REMOTE_WS":/w \
    -v /home/mock_910b:/home/mock_910b:ro \
    -v /root/c48_audit/rsi-mock/mock-hardening:/mock_hardening:ro \
    "$IMAGE" bash /w/in_container.sh "$CASE"
  rc=$?
  echo "===== CASE $CASE rc=$rc ====="
  [ "$rc" -ne 0 ] && RC=$rc
done

exit "$RC"
