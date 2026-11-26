#!/bin/bash
# 容器内：bash -x 跟踪 D 侧启动，dump 完整 argv 展开，定位 --profiler-config 注入点（循环B/#428）。
set -u
export MOCK_KV_CONNECTOR=c48smg
export MOCK_TP_SIZE=2
export MOCK_SERVED_MODEL_NAME=glm-5
export MOCK_REQ_MODEL=glm-5
export MOCK_PP_NUM_LAYERS=78
export MOCK_FAST_WEIGHT_LOAD=1
export MOCK_PP_SIZE=4
export MOCK_PP_LAYER_PARTITION=22,20,20,16
export MOCK_SPEC_CONF_P='{"num_speculative_tokens": 1, "method": "deepseek_mtp", "enforce_eager": true}'
export MOCK_SPEC_CONF_D='{"num_speculative_tokens": 3, "method": "deepseek_mtp"}'
cd /mock_910b/scripts
timeout 25 bash -x start_decoder.sh > /tmp/d_argv.txt 2>&1
echo "=== profiler/exec/spec 展开 ==="
grep -nE 'profiler|exec vllm|SPEC_CFG=' /tmp/d_argv.txt | head -20
echo "=== 尾部 ==="
tail -6 /tmp/d_argv.txt
