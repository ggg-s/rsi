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
  echo "=== r11 knobs ==="
  env | grep -E "^R11_|^E2E_PROBE_R11|^MOCK_NPU_MEM_GB|^KV_OFFLOAD_GB|^MAX_MODEL_LEN|^KV_CACHE_BYTES|^HF_OVERRIDES|^PREFIX_CACHING" | sort
} >> "${LOG}"
KVBYTES=()
if [ -n "${KV_CACHE_BYTES:-}" ]; then
  KVBYTES=(--kv-cache-memory-bytes "${KV_CACHE_BYTES}")
fi
HFARGS=()
if [ -n "${HF_OVERRIDES:-}" ]; then
  HFARGS=(--hf-overrides "${HF_OVERRIDES}")
fi
PREFCACHE=(--enable-prefix-caching)
if [ "${PREFIX_CACHING:-1}" = "0" ]; then
  PREFCACHE=(--no-enable-prefix-caching)
fi
HYBRIDARG=(--no-disable-hybrid-kv-cache-manager)
if [ "${HYBRID:-1}" = "0" ]; then
  HYBRIDARG=(--disable-hybrid-kv-cache-manager)
fi
exec vllm serve /model "${KVBYTES[@]}" "${HFARGS[@]}" \
  --host 127.0.0.1 --port "${PORT:-18732}" \
  --served-model-name dsv4 \
  --max-model-len "${MAX_MODEL_LEN:-1024}" \
  --max-num-batched-tokens "${MAX_BATCHED:-4096}" \
  --max-num-seqs "${MAX_SEQS:-8}" \
  --block-size 32 \
  --gpu-memory-utilization "${GPU_UTIL:-0.5}" \
  "${HYBRIDARG[@]}" \
  --trust-remote-code \
  --tokenizer-mode deepseek_v4 \
  --quantization ascend \
  "${PREFCACHE[@]}" \
  --enable-chunked-prefill \
  --enforce-eager \
  --kv-offloading-size "${KV_OFFLOAD_GB:-8}" \
  --kv-offloading-backend native >> "${LOG}" 2>&1
