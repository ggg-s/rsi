#!/bin/bash
# Host-side (166): start the detached CPU-only mock vLLM server container (R11).
# Mounts this harness dir as /work; override with E2E_W / VLLM_WS / MOCK_PKG /
# MODEL_DIR. CPU-only, no NPU.
set -uo pipefail
W=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
SRC=${VLLM_WS:-/root/blind/src_clean/workspace}
PKG=${MOCK_PKG:-/root/blind_v7/rsi-mock}
MODEL=${MODEL_DIR:-/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8}
IMG=${IMG:-sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3}
NAME=${NAME:-e2e_w6_srv}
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
  -e E2E_PROBE_R57=0 \
  -e E2E_PROBE_R11="${E2E_PROBE_R11:-1}" \
  -e R11_OUT="${R11_OUT:-/work/logs/r11.jsonl}" \
  -e R11_DELAY_S="${R11_DELAY_S:-0}" \
  -e R11_DIGEST="${R11_DIGEST:-1}" \
  -e R11_DIGEST_CAP="${R11_DIGEST_CAP:-8}" \
  -e R11_MARK_ON_LOAD="${R11_MARK_ON_LOAD:-0}" \
  -e R11_MARK_BYTE="${R11_MARK_BYTE:-0x5A}" \
  -e R11_MARK_STORE="${R11_MARK_STORE:-0}" \
  -e R11_FLIP_AFTER_LOAD="${R11_FLIP_AFTER_LOAD:-0}" \
  -e R11_FLIP_AT_OFFSET="${R11_FLIP_AT_OFFSET:-0}" \
  -e PORT="${PORT:-18732}" \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-1024}" \
  -e MAX_BATCHED="${MAX_BATCHED:-4096}" \
  -e MAX_SEQS="${MAX_SEQS:-8}" \
  -e GPU_UTIL="${GPU_UTIL:-0.5}" \
  -e KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-8}" \
  -e KV_CACHE_BYTES="${KV_CACHE_BYTES:-}" \
  -e HF_OVERRIDES="${HF_OVERRIDES:-}" \
  -e PREFIX_CACHING="${PREFIX_CACHING:-1}" \
  -e HYBRID="${HYBRID:-1}" \
  -e TAG="$TAG" \
  "$IMG" -lc "bash /work/scripts/serve_foreground.sh"
echo "container=$(docker ps --filter name=$NAME --format '{{.ID}} {{.Status}}')"
