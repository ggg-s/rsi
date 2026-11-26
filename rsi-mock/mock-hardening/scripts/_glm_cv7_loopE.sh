#!/bin/bash
# 循环E（#431）：AscendStore store/load/reuse 真行为（长稳存活形态，官方 LongCodeQA 32K）。
# 形态 = #426 骨架（C48-SMG plain+store，PP4 22,20,20,16，TP2，MML 262144）+ MOCK_VALIDATE/verbose。
# ROUNDS=2：第 1 轮 D 侧 `wait_for_save` 把完成请求 KV put 进 store pool；第 2 轮同 prompt
#   ⟹ `start_load_kv` 应命中 pool（kvpool_cached_tokens>0）= 前缀复用 load 形态。
# ★2026-10-22 修复：NUM/CONC 改 4（#426 证实的存活形态；此前 NUM=1/CONC=1 单请求命中
#   UP-009 ④ 首块 4096 折半 → PP1 sync a(2048)vs(512) 崩、store 全空）。保留 MOCK_VALIDATE=1
#   （CV7/store 探针必需）。LONGBENCH_ROUNDS=2 供 put(轮1)→load 复用(轮2)。
#   LONGBENCH_OUTLEN 降 16→8（对齐 #426；8 token 快速 decode）。
set -u
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 3
pkill -KILL -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -KILL -f 'load_balance_proxy_server_example' 2>/dev/null || true
sleep 2
rm -f /dev/shm/mock_kv_* /dev/shm/mock_struct_decl_* 2>/dev/null || true
mkdir -p /mock_910b/tmp/cv7e
echo "START $(date -u +%H:%M:%S)" > /mock_910b/tmp/cv7e/run.log
SPEC="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,MOCK_VALIDATE=1,MOCK_STRUCT_VERBOSE=1"
export LONGBENCH_ROUNDS=${LONGBENCH_ROUNDS:-2}
export LONGBENCH_OUTLEN=${LONGBENCH_OUTLEN:-8}
export LONGBENCH_NUM=${LONGBENCH_NUM:-4}
export LONGBENCH_CONC=${LONGBENCH_CONC:-4}
export LONGBENCH_MODEL=glm-5
timeout 10500 bash /mock_910b/_bench_run_longcode.sh "${SPEC}" /mock_910b/tmp/cv7e ${LONGBENCH_SPLIT:-32K} >> /mock_910b/tmp/cv7e/run.log 2>&1
RC=$?
echo "RC=$RC $(date -u +%H:%M:%S)" >> /mock_910b/tmp/cv7e/run.log
ls -la /mock_910b/tmp/cv7e/multi/ 2>/dev/null >> /mock_910b/tmp/cv7e/run.log
echo "STORE_WAIT_P=$(grep -hc 'wait_for_save' /mock_910b/tmp/cv7e/multi/p0.log 2>/dev/null)" >> /mock_910b/tmp/cv7e/run.log
echo "STORE_WAIT_D=$(grep -hc 'wait_for_save' /mock_910b/tmp/cv7e/multi/d0.log 2>/dev/null)" >> /mock_910b/tmp/cv7e/run.log
echo "STORE_LOAD_P=$(grep -hc 'start_load_kv' /mock_910b/tmp/cv7e/multi/p0.log 2>/dev/null)" >> /mock_910b/tmp/cv7e/run.log
echo "STORE_LOAD_D=$(grep -hc 'start_load_kv' /mock_910b/tmp/cv7e/multi/d0.log 2>/dev/null)" >> /mock_910b/tmp/cv7e/run.log
echo "SIDECARS=$(ls /dev/shm/mock_struct_decl_*.json 2>/dev/null | wc -l)" >> /mock_910b/tmp/cv7e/run.log
echo "MUSTMATCH_P=$(grep -hc 'must match the size' /mock_910b/tmp/cv7e/multi/p0.log 2>/dev/null)" >> /mock_910b/tmp/cv7e/run.log
exit $RC
