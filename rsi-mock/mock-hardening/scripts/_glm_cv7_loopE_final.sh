#!/bin/bash
# 循环E/F 终版（#431 + #436/#437）：AscendStore store/load/reuse 真行为（#426 存活骨架）。
#
# ★2026-10-22 裁决链：
#   - #435 受控对照：真正崩溃源 = F18c（SP fake all_gather 条件化 pad-aware），非 MOCK_VALIDATE。
#   - #436/#437 修复（循环F③）：F18c fake **完全对齐真源码 fake**（gather `N*tp` / reduce
#     `N//tp`，pad 不参与）⟹ 应回 #426 类存活；CV7 维度① plain 嵌套/扁平统一口径 ⟹ 传输应零违例。
#   本档意义：① 复现「存活 + 传输通过」 ② DEBUG 采真源码 store/load debug 行
#   （start_load_kv/kvpool_cached_tokens/wait_for_save/pool_worker）⟹ 首次具备观察
#   store-put 复用形态（ROUNDS=2：轮1 put、轮2 同 prompt 应命中 pool）。
#
# 形态 = #426 骨架（C48-SMG plain+store，PP4 22,20,20,16，TP2，MML 262144）+ NUM/CONC=4 +
#   VLLM_LOGGING_LEVEL=DEBUG。Rounds=2：第 1 轮 P 侧 store `wait_for_save` 把完成 KV put 进
#   store pool；第 2 轮同 prompt ⟹ `start_load_kv` 应命中 pool（kvpool_cached_tokens>0）= load 复用。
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
mkdir -p /mock_910b/tmp/cv7e_final
echo "START $(date -u +%H:%M:%S)  loopE-final(no-validate+DEBUG)" > /mock_910b/tmp/cv7e_final/run.log
SPEC="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,VLLM_LOGGING_LEVEL=DEBUG"
export LONGBENCH_ROUNDS=${LONGBENCH_ROUNDS:-2}
export LONGBENCH_OUTLEN=${LONGBENCH_OUTLEN:-8}
export LONGBENCH_NUM=${LONGBENCH_NUM:-4}
export LONGBENCH_CONC=${LONGBENCH_CONC:-4}
export LONGBENCH_MODEL=glm-5
timeout 10500 bash /mock_910b/_bench_run_longcode.sh "${SPEC}" /mock_910b/tmp/cv7e_final ${LONGBENCH_SPLIT:-32K} >> /mock_910b/tmp/cv7e_final/run.log 2>&1
RC=$?
echo "RC=$RC $(date -u +%H:%M:%S)" >> /mock_910b/tmp/cv7e_final/run.log
D=/mock_910b/tmp/cv7e_final
echo "== store/load/reuse 观测摘要 ==" >> "$D/run.log"
echo "MUSTMATCH_P=$(grep -hc 'must match the size' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "START_LOAD_KV_P=$(grep -hc 'start_load_kv' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "WAIT_FOR_SAVE_P=$(grep -hc 'wait_for_save' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "GET_FINISHED_P=$(grep -hc 'get_finished' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "KVPOOL_LOADSPEC_P=$(grep -hc 'kvpool_cached_tokens' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "STORE_PUT_P=$(grep -hcE 'put_kv_cache|save_kv_layer|KV pool worker.*save|KV pool worker.*put|_handle_put|start_saving' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "REUSE_HITS_P=$(grep -h 'kvpool_cached_tokens' $D/multi/p0.log 2>/dev/null | grep -cE ':?[1-9][0-9]*[,) ]|=[1-9][0-9]*[,) ]')" >> "$D/run.log"
echo "STORE_PUT_D=$(grep -hcE 'put_kv_cache|save_kv_layer|KV pool worker.*save|KV pool worker.*put|_handle_put|start_saving' $D/multi/d0.log 2>/dev/null)" >> "$D/run.log"
echo "SIDECARS=$(ls /dev/shm/mock_struct_decl_*.json 2>/dev/null | wc -l)" >> "$D/run.log"
echo "PREFIX_HITS=$(grep -hE 'Prefix cache hit rate' $D/multi/p0.log 2>/dev/null | tail -3)" >> "$D/run.log"
echo "== store/load 相关 debug 行 (前 60) ==" >> "$D/run.log"
grep -hE 'start_load_kv|kvpool_cached_tokens|wait_for_save|ensure_store_initialized|KV pool worker|ascend_store|LOOKUP|saving|save kv|put kv|load kv' $D/multi/p0.log $D/multi/d0.log 2>/dev/null | grep -vE '\[struct\]|register_kv_caches|Acquiring|registered layers' | head -60 >> "$D/run.log"
exit $RC
