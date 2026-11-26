#!/bin/bash
# Shared in-container environment for the mock vLLM runtime (R11).
# VLLM_USE_SIMPLE_KV_OFFLOAD=1 selects the vllm core SimpleCPUOffloadConnector
# (the component under test: vllm/v1/simple_kv_offload/manager.py).
export VLLM_USE_SIMPLE_KV_OFFLOAD=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_VERSION=0.25.1
export TRITON_ASCEND_ARCH=Ascend910B1
export SOC_VERSION=ascend910b1
export TRITON_CACHE_DIR=/work/triton_cache
# Force EXEC_NPU_CMD to resolve aclnn* from our fake vendor tree first.
export ASCEND_CUSTOM_OPP_PATH=/work/mock_patch/fake_opp
export ASCEND_OPP_PATH=/work/mock_patch/fake_opp
export LD_LIBRARY_PATH=/work/mock_patch/fake_libtorch_npu:/work/mock_patch/fake_libopapi:/work/mock_patch/fake_libascendcl${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
mkdir -p /work/triton_cache /work/logs
