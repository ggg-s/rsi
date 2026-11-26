#!/bin/bash
# Host-side (166): start the detached CPU-only mock vLLM server container
# for the R9 held-out run. Uses the proven e2e_w1 harness, but /work points at
# this holdout directory so the R9 read-only probe is installed first on
# PYTHONPATH and its own sitecustomize runs the harness bootstrap verbatim.
set -uo pipefail
IMG=${IMG:-sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3}
NAME=${NAME:-e2e_holdout_r9}
TAG=${TAG:-r9}
E=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
VLLM_WS=${VLLM_WS:-/root/blind/src_clean/workspace}
MOCK_PKG=${MOCK_PKG:-/root/blind_v7/rsi-mock}
MODEL_DIR=${MODEL_DIR:-/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --rm --name "$NAME" --network none --shm-size=16g \
  --entrypoint bash \
  -v "$VLLM_WS":/vllm-workspace:ro \
  -v "$MOCK_PKG":/pkg:ro \
  -v "$E":/work \
  -v "$MODEL_DIR":/model:ro \
  -e PYTHONPATH=/work/mock_patch:/pkg/mock-runtime/mock_packages \
  -e R9_PROBE_OUT=/work/logs/r9_probe.jsonl \
  -e MOCK_AUTOLOAD=1 \
  -e MOCK_NPU_MEM_GB="${MOCK_NPU_MEM_GB:-16}" \
  -e MOCK_FAST_WEIGHT_LOAD=1 \
  -e MOCK_VALIDATE="${MOCK_VALIDATE:-0}" \
  -e E2E_PROBE="${E2E_PROBE:-0}" \
  -e E2E_FORCE_HIT="${E2E_FORCE_HIT:-0}" \
  -e E2E_CONSUMER_RATIOAWARE="${E2E_CONSUMER_RATIOAWARE:-0}" \
  -e E2E_HASHGRAN_DIAG="${E2E_HASHGRAN_DIAG:-0}" \
  -e E2E_HASHGRAN_FIX="${E2E_HASHGRAN_FIX:-0}" \
  -e NO_PREFIX_CACHE="${NO_PREFIX_CACHE:-0}" \
  -e PORT=18080 \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}" \
  -e MAX_BATCHED="${MAX_BATCHED:-2048}" \
  -e MAX_SEQS="${MAX_SEQS:-8}" \
  -e GPU_UTIL="${GPU_UTIL:-0.5}" \
  -e KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-2}" \
  -e GPU_BLOCKS_OVERRIDE="${GPU_BLOCKS_OVERRIDE:-}" \
  -e TAG="$TAG" \
  "$IMG" -lc "bash /work/scripts/serve_foreground.sh"
echo "container=$(docker ps --filter name=$NAME --format '{{.ID}} {{.Status}}')"
