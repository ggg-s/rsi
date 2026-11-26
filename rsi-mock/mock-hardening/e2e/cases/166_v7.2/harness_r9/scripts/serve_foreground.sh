#!/bin/bash
# In-container: run `vllm serve` in the foreground (PID 1). Docker stop -> SIGTERM.
set -uo pipefail
source /work/scripts/ctr_env.sh
TAG="${TAG:-serve}"
LOG="/work/logs/${TAG}.log"
cd /work
echo "=== serve start $(date -Is) tag=${TAG} ===" | tee -a "${LOG}"
EXTRA=()
if [ -n "${GPU_BLOCKS_OVERRIDE:-}" ]; then
  EXTRA+=(--num-gpu-blocks-override "${GPU_BLOCKS_OVERRIDE}")
fi
# R9 control: KV_OFFLOAD_GB=none omits --kv-offloading-size entirely
# (vllm treats kv_offloading_size=None as "offload disabled").
OFFLOAD_ARGS=()
if [ "${KV_OFFLOAD_GB:-2}" != "none" ]; then
  OFFLOAD_ARGS=(--kv-offloading-size "${KV_OFFLOAD_GB:-2}" --kv-offloading-backend native)
fi
PREFIX_FLAG="--enable-prefix-caching"
if [ "${NO_PREFIX_CACHE:-0}" = "1" ]; then
  PREFIX_FLAG="--no-enable-prefix-caching"
fi
exec vllm serve /model "${EXTRA[@]}" \
  --host 127.0.0.1 --port "${PORT:-18080}" \
  --served-model-name dsv4 \
  --max-model-len "${MAX_MODEL_LEN:-2048}" \
  --max-num-batched-tokens "${MAX_BATCHED:-2048}" \
  --max-num-seqs "${MAX_SEQS:-8}" \
  --block-size 32 \
  --gpu-memory-utilization "${GPU_UTIL:-0.5}" \
  --no-disable-hybrid-kv-cache-manager \
  --trust-remote-code \
  --tokenizer-mode deepseek_v4 \
  --quantization ascend \
  ${PREFIX_FLAG} \
  --enable-chunked-prefill \
  --enforce-eager \
  "${OFFLOAD_ARGS[@]}" >> "${LOG}" 2>&1
