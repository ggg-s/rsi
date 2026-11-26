#!/bin/bash
# Host-side (166): start the detached CPU-only mock vLLM server container.
# Mounts this harness dir as /work; override with E2E_W / VLLM_WS / MOCK_PKG /
# MODEL_DIR when the layout differs. CPU-only, no NPU.
set -uo pipefail
W=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
SRC=${VLLM_WS:-/root/blind/src_clean/workspace}
PKG=${MOCK_PKG:-/root/blind_v7/rsi-mock}
MODEL=${MODEL_DIR:-/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8}
IMG=${IMG:-sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3}
NAME=${NAME:-e2e_w2_srv}
TAG=${TAG:-serve}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --rm --name "$NAME" --network none --shm-size=16g \
  --entrypoint bash \
  -v "${SRC}:/vllm-workspace:ro" \
  -v "${PKG}:/pkg:ro" \
  -v "${W}:/work" \
  -v "${MODEL}:/model:ro" \
  -e PYTHONPATH=/work/mock_patch:/pkg/mock-runtime/mock_packages \
  -e MOCK_AUTOLOAD=1 \
  -e MOCK_NPU_MEM_GB="${MOCK_NPU_MEM_GB:-4.0}" \
  -e MOCK_FAST_WEIGHT_LOAD=1 \
  -e MOCK_VALIDATE=0 \
  -e E2E_PROBE=0 \
  -e E2E_PROBE_R57="${E2E_PROBE_R57:-1}" \
  -e R57_OUT="${R57_OUT:-/work/logs/r57.jsonl}" \
  -e R57_DELAY_S="${R57_DELAY_S:-0}" \
  -e R57_DIGEST="${R57_DIGEST:-0}" \
  -e R57_DIGEST_CAP="${R57_DIGEST_CAP:-4}" \
  -e R57_MARK_ON_REUSE="${R57_MARK_ON_REUSE:-0}" \
  -e R57_UNPIN_ON_FLUSH="${R57_UNPIN_ON_FLUSH:-0}" \
  -e R57_UNPIN_ON_LAUNCH="${R57_UNPIN_ON_LAUNCH:-0}" \
  -e R57_SIGNAL_DIR="${R57_SIGNAL_DIR:-}" \
  -e R57_BLOCK_UNTIL_FLUSH="${R57_BLOCK_UNTIL_FLUSH:-0}" \
  -e R57_BLOCK_TIMEOUT_S="${R57_BLOCK_TIMEOUT_S:-600}" \
  -e R57_CONTROL_DRAIN="${R57_CONTROL_DRAIN:-0}" \
  -e R57_FORCE_FLUSH_AT="${R57_FORCE_FLUSH_AT:-0}" \
  -e PORT=18731 \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-1152}" \
  -e MAX_BATCHED="${MAX_BATCHED:-4096}" \
  -e MAX_SEQS="${MAX_SEQS:-8}" \
  -e GPU_UTIL="${GPU_UTIL:-0.5}" \
  -e KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-8}" \
  -e GPU_BLOCKS_OVERRIDE="${GPU_BLOCKS_OVERRIDE:-}" \
  -e KV_CACHE_BYTES="${KV_CACHE_BYTES:-}" \
  -e HF_OVERRIDES="${HF_OVERRIDES:-}" \
  -e TAG="$TAG" \
  "$IMG" -lc "bash /work/scripts/serve_foreground.sh"
echo "container=$(docker ps --filter name=$NAME --format '{{.ID}} {{.Status}}')"
