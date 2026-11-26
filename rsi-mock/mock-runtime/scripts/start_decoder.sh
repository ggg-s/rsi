#!/bin/bash
# Decoder 启动（Mock 版，对照 doc41 §3.3 / doc28 §5）。
#
# 与 prefiller 的差异共 6 处（外层 4 + 内层 2，镜像对称）：
#   [外层] --port D_PORT / kv_role=kv_consumer / kv_port=KV_D_PORT / engine_id=0
#   [内层] MooncakeHybridConnector.kv_role=kv_consumer / kv_port=KV_D_PORT
#
# 用法（容器内）：bash <本仓根>/scripts/start_decoder.sh
# 后台起：nohup bash <本仓根>/scripts/start_decoder.sh > /tmp/d.log 2>&1 &
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/start_common.sh"

# ★与 prefiller 对齐：TP 可 env 覆盖（多实例/多拓扑时可逐实例设定）
TP_SIZE="${MOCK_TP_SIZE:-2}"

mock_log "Decoder: model=${MODEL_PATH} port=${D_PORT} kv_port=${KV_D_PORT} tp=${TP_SIZE}"

python3 -c "
import torch, torch_npu
from mock_torch_npu.memory_watermark import watermark_bytes
print('[decoder] mock 自检: torch', torch.__version__,
      '| torch_npu', type(torch_npu).__module__,
      '| 水位', watermark_bytes() / 2**30, 'GB')
" 2>&1 | tail -3

# ★KV 配置先生成再校验（2026-09-24）：同 start_prefiller.sh —— 命令替换里的
#   `return 2` 不会被 `set -e` 捕获 ⟹ 先捕获，失败即退出。
#   ★末位 `d` = 侧别（D 侧默认**不挂** offload ⟹ 复现生产 137 D 的裸 Mooncake 形态；
#     需要验 D 侧 offload 时设 `MOCK_OFFLOAD_D=1`）。
KV_CFG_D="$(mock_kv_transfer_config kv_consumer "${KV_D_PORT}" 0 d)" || {
  mock_log "[FAIL] KV connector 配置生成失败（见上）"; exit 2; }
# ★同上：chunked-prefill flag 先捕获再校验（不得内联进 exec，理由见上）。
CHUNKED_FLAG="$(mock_chunked_prefill_flag)" || {
  mock_log "[FAIL] chunked-prefill flag 生成失败（见上）"; exit 2; }
# ★`--additional-config` 侧别感知（2026-09-28）：★D 侧显式传 `d` ⟹ 137 D 侧四键 JSON
#   （**键集与 P 不同**，非超集）。这是本项修复的核心：旧形态硬编码了 P 串 ⟹ D 跑错配置。
#   ★函数只输出**纯 JSON**；此处用 `"$( ... )"` 捕获并按**单 argv** 传（避免词拆分）。
ADD_CFG="$(mock_additional_config d)" || {
  mock_log "[FAIL] additional-config 生成失败（见上）"; exit 2; }
# ★非 mtp 三项 137 D 侧参数（`--compilation-config`/`--async-scheduling`/
#   `--model-loader-extra-config=...`）：默认不输出；由 `MOCK_EXTRA_ARGS=1` 打开。
#   ★`readarray < <(...)` 的失败不被 `||` 捕获 ⟹ 先捕获再 split。
_EXTRA_RAW="$(mock_extra_decode_args)" || {
  mock_log "[FAIL] extra decode args 生成失败（见上）"; exit 2; }
readarray -t EXTRA_ARGS <<< "${_EXTRA_RAW}"
if [ -z "${_EXTRA_RAW}" ]; then EXTRA_ARGS=(); fi
unset _EXTRA_RAW
# ★mtp 投机解码（2026-09-28，任务 #194）：137 **只在 D 侧**配投机 ⟹ 只接 decoder。
#   ★C48-SMG（任务 #428）：D 侧 `deepseek_mtp` num3 → side=d 分侧读 MOCK_SPEC_CONF_D。
#   ★函数输出**纯 JSON 值**；空时不输出整个 flag（用数组避免「空 argv 占位」）。
SPEC_CFG="$(mock_speculative_config d)" || {
  mock_log "[FAIL] speculative-config 生成失败（见上）"; exit 2; }
SPEC_ARGS=()
if [ -n "${SPEC_CFG}" ]; then SPEC_ARGS=(--speculative-config "${SPEC_CFG}"); fi
# ★pipeline-parallel（任务 #376 / G1-PP）：`MOCK_PP_SIZE`（默认 0=不接，零变化）。
#   ★side=d（decode 进程）**恒不接 PP**：真源码 `mooncake_hybrid_connector.py:1623`
#   `assert _decode_pp_size == 1` + 137 真实 D 侧无 PP ⟹ `mock_pp_args d` 恒输出空。
_PP_RAW="$(mock_pp_args d)" || {
  mock_log "[FAIL] pipeline-parallel args 生成失败（见上）"; exit 2; }
readarray -t PP_ARGS <<< "${_PP_RAW}"
if [ -z "${_PP_RAW}" ]; then PP_ARGS=(); fi
unset _PP_RAW
mock_pp_export_layer_partition d
# ★kv-cache-dtype（任务 #377）：默认空/auto=不传，零变化。
_KVDT_RAW="$(mock_kv_cache_dtype)" || {
  mock_log "[FAIL] kv-cache-dtype args 生成失败（见上）"; exit 2; }
readarray -t KVDTYPE_ARGS <<< "${_KVDT_RAW}"
if [ -z "${_KVDT_RAW}" ]; then KVDTYPE_ARGS=(); fi
unset _KVDT_RAW
# ★data-parallel（任务 #378 / G-DP + 2026-10-27 分侧）：`MOCK_DP_SIZE_D` 优先（C48 P4/D16
#   1:1 前置，D 侧独立），回退 `MOCK_DP_SIZE`（默认空=不传，零变化；非法 rc=2）。
_DP_RAW="$(mock_dp_args decode)" || {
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
# ★覆盖采集专用 `--shutdown-timeout`（任务 #572）：默认空 = 不传（零变化）。
#   ★不设则 vllm 默认 0 = abort ⟹ SIGTERM 后立即 SIGKILL 子进程 ⟹ coverage 分片全丢。
_SDT_RAW="$(mock_shutdown_timeout_args)" || {
  mock_log "[FAIL] shutdown-timeout args 生成失败（见上）"; exit 2; }
readarray -t SDT_ARGS <<< "${_SDT_RAW}"
if [ -z "${_SDT_RAW}" ]; then SDT_ARGS=(); fi
unset _SDT_RAW
# ★served-model 元信息（任务 #417 / C48-SMG）：默认 dsv4 零变化；GLM 设 glm-5/glm47/glm45。
_META_RAW="$(mock_model_meta_args)" || {
  mock_log "[FAIL] served-model 元信息 args 生成失败（见上）"; exit 2; }
readarray -t META_ARGS <<< "${_META_RAW}"
unset _META_RAW

exec vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port "${D_PORT}" \
  "${META_ARGS[@]}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len "${MOCK_MAX_MODEL_LEN:-1024}" \
  --max-num-batched-tokens "${MOCK_MAX_NUM_BATCHED_TOKENS_D}" \
  --max-num-seqs "${MOCK_MAX_NUM_SEQS_D}" \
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
  "${STS_ARGS[@]}" \
  "${CC_ARGS[@]}" \
  "${PFC_ARGS[@]}" \
  "${SDT_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  --additional-config "${ADD_CFG}" \
  --kv-transfer-config "${KV_CFG_D}"