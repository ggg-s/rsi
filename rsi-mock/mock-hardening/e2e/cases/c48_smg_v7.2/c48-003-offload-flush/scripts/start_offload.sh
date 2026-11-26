#!/bin/bash
# PD 合一（Unified / Colocated）启动（Mock 版）—— 任务 #140，主人 2026-09-21 要求。
#
# **与 P/D 分离的本质差异（只有一处，但决定架构）**：
#   ★**不传 `--kv-transfer-config`** ⟹ 不起任何 KV connector ⟹
#     prefill 产生的 KV 就留在**本实例**的 KV cache 里，decode 阶段直接读本地
#     缓存，**不发生跨实例 KV 传输**。这就是"PD 合一"。
#   （对照：`start_prefiller.sh` 传 MooncakeHybridConnector + kv_role=kv_producer，
#     `start_decoder.sh` 传 kv_role=kv_consumer ⟹ KV 经 mock mooncake 从 P 传到 D。）
#
# **为什么要两条都跑**：主人要求"跑通 pd 合一的推理，pd 分离的推理" —— 两条路径
#   在 vllm 里走**不同的调度/缓存分支**（分离态要经 `KVConnector` 的
#   `save_kv_layer`/`wait_for_save`/`start_load_kv`，合一态直接本地复用），
#   都要在 mock 下验通。
#
# 用法（容器内）：bash <本仓根>/scripts/start_unified.sh
# 后台起：setsid bash <本仓根>/scripts/start_unified.sh > /tmp/u.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/start_common.sh"

# 规模参数化（与 prefiller 同口径，E4-9）
TP_SIZE="${MOCK_TP_SIZE:-2}"

mock_log "Unified(PD 合一): model=${MODEL_PATH} port=${UNIFIED_PORT} tp=${TP_SIZE}"
[ -d "${MODEL_PATH}" ] || { echo "FAIL: 模型目录不存在 ${MODEL_PATH}" >&2; exit 1; }

python3 -c "
import torch, torch_npu
from mock_torch_npu.memory_watermark import watermark_bytes
print('[unified] mock 自检: torch', torch.__version__,
      '| torch_npu', type(torch_npu).__module__,
      '| 水位', watermark_bytes() / 2**30, 'GB')
from mock_mooncake import contract
print('[unified] 校验器开关 _HOOK_ENABLED =', getattr(contract, '_HOOK_ENABLED', '?'))
" 2>&1 | tail -3

# ★chunked-prefill flag 先捕获再校验（与 prefiller/decoder 同）：命令替换里的
#   `return 2` 不会被 `set -e` 捕获 ⟹ 不得内联进 exec 参数串（否则空 flag 静默传下去）。
CHUNKED_FLAG="$(mock_chunked_prefill_flag)" || {
  mock_log "[FAIL] chunked-prefill flag 生成失败（见上）"; exit 2; }
# ★`--additional-config`（2026-09-28）：合一实例**无 P/D 侧别**，保持旧行为（P 侧三键）
#   ⟹ 显式传 `p`。★这是"默认行为零变化"红线的保证（旧形态就是 P 串）。
#   ★函数只输出**纯 JSON** ⟹ `"$( ... )"` 按单 argv 传（避免词拆分）。
ADD_CFG="$(mock_additional_config p)" || {
  mock_log "[FAIL] additional-config 生成失败（见上）"; exit 2; }
# ★非 mtp 三项：默认不输出（合一实例同样受开关控）；每行一 argv ⟹ 先捕获再 split。
_EXTRA_RAW="$(mock_extra_decode_args)" || {
  mock_log "[FAIL] extra decode args 生成失败（见上）"; exit 2; }
readarray -t EXTRA_ARGS <<< "${_EXTRA_RAW}"
if [ -z "${_EXTRA_RAW}" ]; then EXTRA_ARGS=(); fi
unset _EXTRA_RAW
# ★pipeline-parallel（任务 #376 / G1-PP）：`MOCK_PP_SIZE`（默认 0=不接，零变化；
#   side=u=PD 合一引擎 ⟹ 透传（预填/解码同进程，PP 模型并行合法）。
_PP_RAW="$(mock_pp_args u)" || {
  mock_log "[FAIL] pipeline-parallel args 生成失败（见上）"; exit 2; }
readarray -t PP_ARGS <<< "${_PP_RAW}"
if [ -z "${_PP_RAW}" ]; then PP_ARGS=(); fi
unset _PP_RAW
mock_pp_export_layer_partition u
# ★kv-cache-dtype（任务 #377）：默认空/auto=不传，零变化。
_KVDT_RAW="$(mock_kv_cache_dtype)" || {
  mock_log "[FAIL] kv-cache-dtype args 生成失败（见上）"; exit 2; }
readarray -t KVDTYPE_ARGS <<< "${_KVDT_RAW}"
if [ -z "${_KVDT_RAW}" ]; then KVDTYPE_ARGS=(); fi
unset _KVDT_RAW
# ★data-parallel（任务 #378 / G-DP）：`MOCK_DP_SIZE` 等（默认空=不传，零变化；非法 rc=2）。
_DP_RAW="$(mock_dp_args unified)" || {
  mock_log "[FAIL] data-parallel args 生成失败（见上）"; exit 2; }
readarray -t DP_ARGS <<< "${_DP_RAW}"
if [ -z "${_DP_RAW}" ]; then DP_ARGS=(); fi
unset _DP_RAW
# ★partial-prefill（任务 #380 / G-CHUNK）：`MOCK_MAX_NUM_PARTIAL_PREFILLS` 等
#   （默认空=不传，零变化；非法 rc=2）。
_PPREF_RAW="$(mock_partial_prefill_args)" || {
  mock_log "[FAIL] partial-prefill args 生成失败（见上）"; exit 2; }
readarray -t PPREF_ARGS <<< "${_PPREF_RAW}"
if [ -z "${_PPREF_RAW}" ]; then PPREF_ARGS=(); fi
unset _PPREF_RAW
# ★ep-weight-filter（任务 #381 / G-EPWF）：`MOCK_EP_WEIGHT_FILTER`（默认 0=不传，零变化）。
_EPWF_FLAG="$(mock_ep_weight_filter_flag)" || {
  mock_log "[FAIL] ep-weight-filter flag 生成失败（见上）"; exit 2; }
EPWF_ARGS=()
if [ -n "${_EPWF_FLAG}" ]; then EPWF_ARGS=("${_EPWF_FLAG}"); fi
# ★prefix-caching（任务 #382 / G-PC）：`MOCK_ENABLE_PREFIX_CACHING`（默认 1=--enable...，零变化）。
PC_FLAG="$(mock_prefix_caching_flag)" || {
  mock_log "[FAIL] prefix-caching flag 生成失败（见上）"; exit 2; }
# ★context-parallel（任务 #387 / G-CP）：`MOCK_DECODE_CP_SIZE`/`MOCK_CP_KV_INTERLEAVE`/
#   `MOCK_PREFILL_CP_SIZE`（默认空=不传，零变化；非法 rc=2）。
_CP_RAW="$(mock_context_parallel_args)" || {
  mock_log "[FAIL] context-parallel args 生成失败（见上）"; exit 2; }
readarray -t CP_ARGS <<< "${_CP_RAW}"
if [ -z "${_CP_RAW}" ]; then CP_ARGS=(); fi
unset _CP_RAW
# ★kv-offloading（任务 #388 / G-KVOFF）：`MOCK_KV_OFFLOAD_SIZE`/`MOCK_KV_OFFLOAD_BACKEND`
#   （默认空=不传，零变化；非法 rc=2）。
_KVO_RAW="$(mock_kv_offload_args)" || {
  mock_log "[FAIL] kv-offloading args 生成失败（见上）"; exit 2; }
readarray -t KVO_ARGS <<< "${_KVO_RAW}"
if [ -z "${_KVO_RAW}" ]; then KVO_ARGS=(); fi
unset _KVO_RAW
# C48-003: explicit GPU KV budget override (to squeeze blocks -> preemption).
KVCB_ARGS=()
if [ -n "${MOCK_KV_CACHE_MEMORY_BYTES:-}" ]; then
  KVCB_ARGS=(--kv-cache-memory-bytes "${MOCK_KV_CACHE_MEMORY_BYTES}")
fi
# ★C48-SMG 三个透传小键（任务 #417）：`--safetensors-load-strategy`/`--compilation-config`/
#   `--profiler-config`（默认空=不传，零变化；非法 rc=2）。
_STS_RAW="$(mock_safetensors_load_strategy)" || {
  mock_log "[FAIL] safetensors-load-strategy args 生成失败（见上）"; exit 2; }
readarray -t STS_ARGS <<< "${_STS_RAW}"
if [ -z "${_STS_RAW}" ]; then STS_ARGS=(); fi
unset _STS_RAW
_CC_RAW="$(mock_compilation_config)" || {
  mock_log "[FAIL] compilation-config args 生成失败（见上）"; exit 2; }
readarray -t CC_ARGS <<< "${_CC_RAW}"
if [ -z "${_CC_RAW}" ]; then CC_ARGS=(); fi
unset _CC_RAW
_PFC_RAW="$(mock_profiler_config)" || {
  mock_log "[FAIL] profiler-config args 生成失败（见上）"; exit 2; }
readarray -t PFC_ARGS <<< "${_PFC_RAW}"
if [ -z "${_PFC_RAW}" ]; then PFC_ARGS=(); fi
unset _PFC_RAW
# ★served-model 元信息（任务 #417）：默认 dsv4/deepseek_v4/deepseek_v4 ⟹ argv 逐字零变化；
#   GLM-C48-SMG 设 MOCK_SERVED_MODEL_NAME=glm-5/MOCK_TOOL_PARSER=glm47/MOCK_REASONING_PARSER=glm45。
_META_RAW="$(mock_model_meta_args)" || {
  mock_log "[FAIL] served-model 元信息 args 生成失败（见上）"; exit 2; }
readarray -t META_ARGS <<< "${_META_RAW}"
unset _META_RAW

# ★与 prefiller/decoder 的**唯一差异**：末尾**没有** `--kv-transfer-config`。
exec vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port "${UNIFIED_PORT}" \
  "${META_ARGS[@]}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len "${MOCK_MAX_MODEL_LEN:-1024}" \
  --max-num-batched-tokens "${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}" \
  --max-num-seqs "${MOCK_MAX_NUM_SEQS:-2}" \
  --no-disable-hybrid-kv-cache-manager \
  --trust-remote-code \
  --block-size 32 \
  --tokenizer-mode deepseek_v4 \
  --enable-auto-tool-choice \
  --gpu-memory-utilization "${MOCK_GPU_MEM_UTIL}" \
  --quantization ascend \
  --enforce-eager \
  "${PC_FLAG}" \
  "${CHUNKED_FLAG}" \
  "${EXTRA_ARGS[@]}" \
  "${PP_ARGS[@]}" \
  "${KVDTYPE_ARGS[@]}" \
  "${DP_ARGS[@]}" \
  "${PPREF_ARGS[@]}" \
  "${EPWF_ARGS[@]}" \
  "${CP_ARGS[@]}" \
  "${KVO_ARGS[@]}" \
  "${KVCB_ARGS[@]}" \
  "${STS_ARGS[@]}" \
  "${CC_ARGS[@]}" \
  "${PFC_ARGS[@]}" \
  --additional-config "${ADD_CFG}"