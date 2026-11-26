#!/bin/bash
# 循环F③ #438：CV7 维度①/④ PP 分段豁免修复后的决定性复跑（容器 E2E）。
#
# 目的：验证「D 全量 177 vs 单段声明 36」的 328 条 CV7 假阳性 ⟹ 0，
# 且不引入新假阳性（段内真错位仍抓）。复用 #426/cv7e_final 骨架
# （C48-SMG plain+store, PP4 22,20,20,16, TP2, MML 262144, ROUNDS=2）。
#
# ★判据（复跑后人工/脚本判读）：
#   - d0.log ValidationError 计数 ⟹ 应为 **0**（旧版 328）；
#   - 附带观察 store/load（与 cv7e_final 对齐：STORE_PUT / START_LOAD_KV）。
set -u
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -TERM -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -TERM -f 'load_balance_proxy_server_example' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
pkill -KILL -f 'mock_910b/vllm_src/examples' 2>/dev/null || true
pkill -KILL -f 'load_balance_proxy_server_example' 2>/dev/null || true
rm -f /dev/shm/mock_kv_* /dev/shm/mock_struct_decl_* 2>/dev/null || true
mkdir -p /mock_910b/tmp/cv7e_ppfix3
echo "START $(date -u +%H:%M:%S)  loopF3-ppfix3(info-gate-dim13)(PP4 CV7-exempt)" > /mock_910b/tmp/cv7e_ppfix3/run.log
SPEC="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,VLLM_LOGGING_LEVEL=DEBUG"
export LONGBENCH_ROUNDS=${LONGBENCH_ROUNDS:-2}
export LONGBENCH_OUTLEN=${LONGBENCH_OUTLEN:-8}
export LONGBENCH_NUM=${LONGBENCH_NUM:-4}
export LONGBENCH_CONC=${LONGBENCH_CONC:-4}
export LONGBENCH_MODEL=glm-5
timeout 10500 bash /mock_910b/_bench_run_longcode.sh "${SPEC}" /mock_910b/tmp/cv7e_ppfix3 ${LONGBENCH_SPLIT:-32K} >> /mock_910b/tmp/cv7e_ppfix3/run.log 2>&1
RC=$?
echo "RC=$RC $(date -u +%H:%M:%S)" >> /mock_910b/tmp/cv7e_ppfix3/run.log
D=/mock_910b/tmp/cv7e_ppfix3
echo "== CV7 违例计数（#438 判据：d0/p0 违例应 0）==" >> "$D/run.log"
echo "CV7_VIOL_P=$(grep -ac 'ValidationError' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "CV7_VIOL_D=$(grep -ac 'ValidationError' $D/multi/d0.log 2>/dev/null)" >> "$D/run.log"
echo "CV7_DIM_BLOCKSIZE=$(grep -aoE '无法比对 block_size' $D/multi/d0.log 2>/dev/null | wc -l)" >> "$D/run.log"
echo "CV7_DIM_COUNT=$(grep -aoE 'addr group 数量不一致' $D/multi/d0.log 2>/dev/null | wc -l)" >> "$D/run.log"
echo "CV7_DIM_OTHER=$(grep -aoE '\[CV7-结构\] [^,：:]*' $D/multi/d0.log 2>/dev/null | grep -avE '无法比对 block_size|数量不一致' | sort | uniq -c | tr '\n' ';')" >> "$D/run.log"
echo "CV7_VIOL_TEXT=$(grep -aoE 'D 实际 [0-9]+ 组 vs P 声明 [0-9]+ 组' $D/multi/d0.log 2>/dev/null | sort | uniq -c | tr '\n' ';')" >> "$D/run.log"
echo "== store/load/reuse 观测摘要 ==" >> "$D/run.log"
echo "MUSTMATCH_P=$(grep -hc 'must match the size' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "START_LOAD_KV_P=$(grep -hc 'start_load_kv' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "STORE_PUT_P=$(grep -hcE 'put_kv_cache|save_kv_layer|KV pool worker.*save|KV pool worker.*put|_handle_put|start_saving' $D/multi/p0.log 2>/dev/null)" >> "$D/run.log"
echo "STORE_PUT_D=$(grep -hcE 'put_kv_cache|save_kv_layer|KV pool worker.*save|KV pool worker.*put|_handle_put|start_saving' $D/multi/d0.log 2>/dev/null)" >> "$D/run.log"
echo "PREFIX_HITS=$(grep -hE 'Prefix cache hit rate' $D/multi/p0.log 2>/dev/null | tail -2)" >> "$D/run.log"
exit $RC
