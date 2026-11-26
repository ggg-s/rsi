#!/bin/bash
# Host-side driver (199): one fresh CPU-only container per case.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REMOTE_WS=${REMOTE_WS:-/root/c48_e2e_w4}
IMAGE=sangfor-vllm-ascend-glm5.2:v0.23.1
CASE="${1:-glm_offload}"
TAG="${RUN_TAG:-$CASE}"
mkdir -p "$REMOTE_WS/logs" "$REMOTE_WS/evidence"
NAME="c48e2e_w4_${TAG}_$$"
echo "===== CASE $CASE TAG $TAG container $NAME ====="
docker run --rm --network none --name "$NAME" \
  --shm-size=32g --memory=300g --cpus=32 \
  -e RUN_TAG="$TAG" \
  -e NW="${NW:-3}" -e NWORDS="${NWORDS:-250}" -e NTOK="${NTOK:-300}" \
  -e R57_DELAY_S="${R57_DELAY_S:-0}" \
  -e R57_HOLD_UNTIL_FLUSH="${R57_HOLD_UNTIL_FLUSH:-0}" \
  -e R57_DRAIN_BEFORE_FLUSH="${R57_DRAIN_BEFORE_FLUSH:-0}" \
  -e MOCK_C48_003_PROBE="${MOCK_C48_003_PROBE:-1}" \
  -v "$REMOTE_WS":/w \
  -v /home/mock_910b:/home/mock_910b:ro \
  -v /root/c48_audit/rsi-mock/mock-hardening:/mock_hardening:ro \
  "$IMAGE" bash /w/in_container_003.sh "$CASE"
rc=$?
echo "===== CASE $CASE TAG $TAG rc=$rc ====="
exit "$rc"
