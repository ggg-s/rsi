#!/bin/bash
# In-container: run `vllm serve` in the foreground (PID 1). docker stop -> SIGTERM.
set -uo pipefail
source /work/scripts/ctr_env.sh
export VLLM_SERVER_DEV_MODE=1
TAG="${TAG:-serve}"
LOG="/work/logs/${TAG}.log"
cd /work
: > "${LOG}"
{
  echo "=== serve start $(date -Is) tag=${TAG} ==="
  echo "=== r57 knobs ==="
  env | grep -E "^R57_|^E2E_PROBE_R57|^MOCK_NPU_MEM_GB|^KV_OFFLOAD_GB|^MAX_MODEL_LEN" | sort
} >> "${LOG}"
KVBYTES=()
if [ -n "${KV_CACHE_BYTES:-}" ]; then
  KVBYTES=(--kv-cache-memory-bytes "${KV_CACHE_BYTES}")
fi
HFARGS=()
if [ -n "${HF_OVERRIDES:-}" ]; then
  HFARGS=(--hf-overrides "${HF_OVERRIDES}")
fi
exec vllm serve /model "${KVBYTES[@]}" "${HFARGS[@]}" \
  --host 127.0.0.1 --port "${PORT:-18731}" \
  --served-model-name dsv4 \
  --max-model-len "${MAX_MODEL_LEN:-1152}" \
  --max-num-batched-tokens "${MAX_BATCHED:-4096}" \
  --max-num-seqs "${MAX_SEQS:-8}" \
  --block-size 32 \
  --gpu-memory-utilization "${GPU_UTIL:-0.5}" \
  --no-disable-hybrid-kv-cache-manager \
  --trust-remote-code \
  --tokenizer-mode deepseek_v4 \
  --quantization ascend \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enforce-eager \
  --kv-offloading-size "${KV_OFFLOAD_GB:-8}" \
  --kv-offloading-backend native >> "${LOG}" 2>&1
