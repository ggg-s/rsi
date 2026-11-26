#!/bin/bash
# Prefiller 启动（Mock 版，对照 doc41 §3.2 / doc28 §4）。
#
# 用法（容器内）：bash <本仓根>/scripts/start_prefiller.sh
# 后台起：nohup bash <本仓根>/scripts/start_prefiller.sh > /tmp/p.log 2>&1 &
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/start_common.sh"

# ★E4-9 规模参数化：TP 默认 2，可用 MOCK_TP_SIZE 覆盖（调试可设 1 排除跨 worker 同步）
TP_SIZE="${MOCK_TP_SIZE:-2}"

mock_log "Prefiller: model=${MODEL_PATH} port=${P_PORT} kv_port=${KV_P_PORT} tp=${TP_SIZE}"
[ -d "${MODEL_PATH}" ] || { echo "FAIL: 模型目录不存在 ${MODEL_PATH}" >&2; exit 1; }

# 自检：确认 sitecustomize 自动注入真的生效（与 vllm CLI 走同一条路径）
python3 -c "
import torch, torch_npu
from mock_torch_npu.memory_watermark import watermark_bytes
print('[prefiller] mock 自检: torch', torch.__version__,
      '| torch_npu', type(torch_npu).__module__,
      '| 水位', watermark_bytes() / 2**30, 'GB')
" 2>&1 | tail -3

# ★KV 配置先生成再校验（2026-09-24）：`$(mock_kv_transfer_config ...)` 直接内联在
#   `exec vllm serve` 的参数串里时，函数 `return 2`（非法 env）**不会**中断脚本
#   （命令替换的失败被 `set -e` 忽略）⟹ 会静默把空/污染串传给 vllm，报错与根因相隔很远。
#   ⟹ 改为先捕获，失败即退出（对齐"配置非法就别启动"）。
#   ★末位 `p` = 侧别（P 侧默认挂 offload，可用 `MOCK_OFFLOAD_P=0` 关掉）。
KV_CFG_P="$(mock_kv_transfer_config kv_producer "${KV_P_PORT}" 1 p)" || {
  mock_log "[FAIL] KV connector 配置生成失败（见上）"; exit 2; }
# ★同上理由（见上段注释）：chunked-prefill flag 也**先捕获再校验**，非法 env 立即退出，
#   不得内联进 exec 参数串（否则命令替换的失败被 `set -e` 忽略 ⟹ 空 flag 静默传下去）。
CHUNKED_FLAG="$(mock_chunked_prefill_flag)" || {
  mock_log "[FAIL] chunked-prefill flag 生成失败（见上）"; exit 2; }
# ★`--additional-config` 侧别感知（2026-09-28）：P 侧显式传 `p` ⟹ 137 P 侧三键 JSON。
#   ★函数只输出**纯 JSON**；此处用 `"$( ... )"` 捕获并按**单 argv** 传（避免词拆分）。
#   先捕获再校验（同上：命令替换里的 return 2 不被 set -e 捕获）。
ADD_CFG="$(mock_additional_config p)" || {
  mock_log "[FAIL] additional-config 生成失败（见上）"; exit 2; }
# ★非 mtp 三项 137 D 侧参数：**每行一 argv**。★`readarray < <(...)` 的失败**不会被 ||
#   捕获**（进程替换恒成功）⟹ 先捕获到变量（可判 rc）再 split 进数组。
_EXTRA_RAW="$(mock_extra_decode_args)" || {
  mock_log "[FAIL] extra decode args 生成失败（见上）"; exit 2; }
readarray -t EXTRA_ARGS <<< "${_EXTRA_RAW}"
# ★空输出时 readarray 会得到 1 个空串元素 ⟹ 显式清空（否则会传一个空 argv）。
if [ -z "${_EXTRA_RAW}" ]; then EXTRA_ARGS=(); fi
unset _EXTRA_RAW
# ★pipeline-parallel（任务 #376 / G1-PP）：`MOCK_PP_SIZE`（默认 0=不接，零变化；
#   side=p=prefill 侧接 PP -- 2026-10-20 修复后 D 侧恒 PP=1）。
#   ★每行一 argv（同 EXTRA_ARGS 手法）；★先捕获到变量（可判 rc）再 split。
_PP_RAW="$(mock_pp_args p)" || {
  mock_log "[FAIL] pipeline-parallel args 生成失败（见上）"; exit 2; }
readarray -t PP_ARGS <<< "${_PP_RAW}"
if [ -z "${_PP_RAW}" ]; then PP_ARGS=(); fi
unset _PP_RAW
# ★**必须在当前 shell** 导出层切法 env（进程替换子 shell 的 export 出不去）。
#   仅 P 侧导出（side=p）；decode 进程 side=d 恒不导出。
mock_pp_export_layer_partition p
# ★kv-cache-dtype（任务 #377 / G-KVDTYPE）：`MOCK_KV_CACHE_DTYPE`（默认空/auto=不传，零变化）。
_KVDT_RAW="$(mock_kv_cache_dtype)" || {
  mock_log "[FAIL] kv-cache-dtype args 生成失败（见上）"; exit 2; }
readarray -t KVDTYPE_ARGS <<< "${_KVDT_RAW}"
if [ -z "${_KVDT_RAW}" ]; then KVDTYPE_ARGS=(); fi
unset _KVDT_RAW
# ★data-parallel（任务 #378 / G-DP + 2026-10-27 分侧）：`MOCK_DP_SIZE_P` 优先（C48 P4/D16
#   1:1 前置，P 侧独立），回退 `MOCK_DP_SIZE`（默认空=不传，零变化；非法 rc=2）。
_DP_RAW="$(mock_dp_args prefill)" || {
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
# ★served-model 元信息（任务 #417 / C48-SMG）：`mock_model_meta_args`（默认 dsv4/deepseek_v4
#   ⟹ argv 逐字零变化；GLM-C48-SMG 设 MOCK_SERVED_MODEL_NAME=glm-5/MOCK_TOOL_PARSER=glm47/
#   MOCK_REASONING_PARSER=glm45）。
_META_RAW="$(mock_model_meta_args)" || {
  mock_log "[FAIL] served-model 元信息 args 生成失败（见上）"; exit 2; }
readarray -t META_ARGS <<< "${_META_RAW}"
unset _META_RAW
# ★speculative-config 分侧接入（任务 #428 / C48-SMG）：P 侧 `deepseek_mtp` num1
#   （D 侧 num3，见 start_decoder.sh）⟹ side=p 分侧读 MOCK_SPEC_CONF_P。
#   ★函数输出**纯 JSON 值**；空时不输出整个 flag（用数组避免「空 argv 占位」）。
SPEC_CFG="$(mock_speculative_config p)" || {
  mock_log "[FAIL] speculative-config 生成失败（见上）"; exit 2; }
SPEC_ARGS=()
if [ -n "${SPEC_CFG}" ]; then SPEC_ARGS=(--speculative-config "${SPEC_CFG}"); fi
unset SPEC_CFG
# ★api-server-count / kv-cache-memory-bytes（2026-10-30 校准 [id:2mvrkh]）：137 **P 侧专属**
#   （D 侧无此两键，勿在 decoder 传）。默认空 = 不输出（零变化）；1:1 P 侧设
#   MOCK_API_SERVER_COUNT=4 / MOCK_KV_CACHE_MEMORY_BYTES=17179869184。数组形式防空 argv。
API_ARGS=(); if [ -n "${MOCK_API_SERVER_COUNT}" ]; then API_ARGS=(--api-server-count "${MOCK_API_SERVER_COUNT}"); fi
KVCB_ARGS=(); if [ -n "${MOCK_KV_CACHE_MEMORY_BYTES}" ]; then KVCB_ARGS=(--kv-cache-memory-bytes "${MOCK_KV_CACHE_MEMORY_BYTES}"); fi

exec vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port "${P_PORT}" \
  "${META_ARGS[@]}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len "${MOCK_MAX_MODEL_LEN:-1024}" \
  --max-num-batched-tokens "${MOCK_MAX_NUM_BATCHED_TOKENS_P}" \
  --max-num-seqs "${MOCK_MAX_NUM_SEQS_P}" \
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
  "${API_ARGS[@]}" \
  "${KVCB_ARGS[@]}" \
  --additional-config "${ADD_CFG}" \
  --kv-transfer-config "${KV_CFG_P}"