#!/bin/bash
# In-container boot probe: vllm serve against the read-only model dir.
set -uo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_VERSION=0.25.1
export TRITON_ASCEND_ARCH=Ascend910B1
export SOC_VERSION=ascend910b1
export TRITON_CACHE_DIR=/work/triton_cache
# Force the C(host) EXEC_NPU_CMD resolver to fall back to dlopen("libopapi.so"),
# which resolves to our fake stub dir (first on LD_LIBRARY_PATH) instead of
# CANN's real vendor libcust_opapi.so (whose HcPre needs a real NPU).
unset ASCEND_OPP_PATH ASCEND_CUSTOM_OPP_PATH
export LD_LIBRARY_PATH=/work/mock_patch/fake_libtorch_npu:/work/mock_patch/fake_libopapi:/work/mock_patch/fake_libascendcl${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
mkdir -p /work/triton_cache
PORT="${PORT:-18080}"
TAG="${TAG:-boot}"
LOG="/work/logs/${TAG}.log"
mkdir -p /work/logs
cd /work

echo "=== env ==="
env | grep -E "MOCK_|PYTHONPATH|VLLM_" | sort

echo "=== starting vllm serve (port ${PORT}) ==="
vllm serve /model \
  --host 127.0.0.1 --port "${PORT}" \
  --served-model-name dsv4 \
  --max-model-len 2048 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 8 \
  --block-size 32 \
  --gpu-memory-utilization 0.5 \
  --no-disable-hybrid-kv-cache-manager \
  --trust-remote-code \
  --tokenizer-mode deepseek_v4 \
  --quantization ascend \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enforce-eager \
  --kv-offloading-size 2 \
  --kv-offloading-backend native \
  > "${LOG}" 2>&1 &
PID=$!
echo "server pid=${PID}"

HEALTH=no
for i in $(seq 1 150); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "HEALTH_OK after $((i*2))s"
    HEALTH=yes
    break
  fi
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "SERVER_EXITED after ~$((i*2))s"
    break
  fi
  sleep 2
done

echo "=== health check final ==="
curl -s -o /dev/null -w "health_code=%{http_code}\n" "http://127.0.0.1:${PORT}/health" || true

kill -TERM "${PID}" 2>/dev/null || true
sleep 3
kill -KILL "${PID}" 2>/dev/null || true
wait "${PID}" 2>/dev/null
echo "=== result: HEALTH=${HEALTH} ==="
echo "=== log tail ==="
tail -150 "${LOG}"
