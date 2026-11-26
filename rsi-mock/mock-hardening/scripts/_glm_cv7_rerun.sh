#!/bin/bash
# 循环D（#430）：GLM C48-SMG CV7 判据真跑采集（#426 长稳存活形态）。
# 采两侧 mock_struct_decl_<engine>.json + CV7 结果；保留 tmpdir。
set -u
# 预清理残留 mock-owned 进程 + stale mock_kv shm（否则新实例 ZMQ 初始化 KeyboardInterrupt）
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 3
pkill -KILL -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -KILL -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 2
rm -f /dev/shm/mock_kv_* /dev/shm/mock_struct_decl_* 2>/dev/null || true
mkdir -p /mock_910b/tmp/cv7d
echo "START $(date -u +%H:%M:%S)" > /mock_910b/tmp/cv7d/run.log
export MOCK_E2E_KEEP_TMPDIR=1
export MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8
export MOCK_SERVED_MODEL_NAME=glm-5
export MOCK_REQ_MODEL=glm-5
export MOCK_TOOL_PARSER=glm47
export MOCK_REASONING_PARSER=glm45
export MOCK_KV_CONNECTOR=c48smg
export MOCK_TP_SIZE=2
export MOCK_PP_SIZE=4
export MOCK_PP_LAYER_PARTITION=22,20,20,16
export MOCK_PP_NUM_LAYERS=78
export MOCK_FAST_WEIGHT_LOAD=1
# ★循环D：production 档 + HUGE_PROMPT + MOCK_STRUCT_VERBOSE。
#   ○ #426 实证：C48-SMG PP4/SP 下短/中单块 prefill（REPEAT=40≈840 token、4~15 token
#     decode 批）崩 UP-009（`:2907` 段间 intermediate 行数系统性错配 → a(421) vs
#     b(105) / a(8) vs b(2) / a(2) vs b(0)）；而 **15K~26K 多步 chunked prefill
#     （4096/步）全存活**（24 请求零 "must match the size"）⟹ 用 REPEAT=800
#     （GLM ≈21 token/repeat ⟹ ≈16.8K token = 4~5 步 chunk）复刻 #426 存活区，让请求
#     **真存活** ⟹ P→D 真传输 ⟹ D 侧 CV7（remote-channel + on_transfer 校验器）真触发
#     ⟹ 结构声明 / sidecar / 违例账本全可采。
#   ○ MOCK_STRUCT_VERBOSE=1：让 `_register` 真打 `[struct] registered pid=...` 行
#     （分辨"包装没被调" vs "调了但 kv_role/engine_id 不满足发布条件"；此前
#     sidecar 恒缺但 verbose 关，无法归因）。
#   ○ 请求超时：VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT 由 production 档设为 3600s；
#     ★旧「mock P 假算 ~5.8 tok/s」统计已证伪（主人 2026-10-22 裁定：假算子短路、无真实
#     张量计算 ⟹ prefill 很快）；16.8K token 请求在 60min 窗口内完成（#426 同量级实证通过）。
export MOCK_PROFILE_HUGE_PROMPT=1
export MOCK_PROFILE_HUGE_REPEAT=${MOCK_PROFILE_HUGE_REPEAT:-800}
export MOCK_STRUCT_VERBOSE=1
bash /mock_910b/scripts/e2e_acceptance.sh --profile production >> /mock_910b/tmp/cv7d/run.log 2>&1
RC=$?
echo "RC=$RC" >> /mock_910b/tmp/cv7d/run.log
echo "KEEP_TMPDIR=$(grep '保留 tmpdir' /mock_910b/tmp/cv7d/run.log | tail -1)" >> /mock_910b/tmp/cv7d/run.log
echo "SIDECARS=$(ls /dev/shm/mock_struct_decl_*.json 2>/dev/null | wc -l)" >> /mock_910b/tmp/cv7d/run.log
VERBOSE_REGISTERED=$(grep -h '\[struct\] registered' /mock_910b/tmp/mock_e2e.*/p.log /mock_910b/tmp/mock_e2e.*/d.log 2>/dev/null | wc -l)
echo "VERBOSE_REGISTERED=${VERBOSE_REGISTERED}" >> /mock_910b/tmp/cv7d/run.log
exit $RC
