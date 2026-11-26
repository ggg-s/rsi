#!/bin/bash
# Host-side (166): build all mock C artifacts into <harness>/mock_patch (writable).
#   - fake_libtorch_npu/libtorch_npu.so   (c10_npu/at_npu shim)
#   - fake_libascendcl/libascendcl.so     (acl shim)
#   - fake_libopapi/{libcust_opapi,...}.so (aclnn stubs)
#   - vllm_ascend_C_meta/libvllm_ascend_C.so (real host-check ops, CPU dual key)
# Same builder as the W1 harness; only the harness root variable differs (E2E_W).
# Skip with E2E_SKIP_PREPARE=1 when the artifacts are already built.
set -uo pipefail
if [ "${E2E_SKIP_PREPARE:-0}" = "1" ]; then
  echo "prepare_all: skipped (E2E_SKIP_PREPARE=1)"
  exit 0
fi
IMG=${IMG:-sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3}
E=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}
VLLM_WS=${VLLM_WS:-/root/blind/src_clean/workspace}
MOCK_PKG=${MOCK_PKG:-/root/blind_v7/rsi-mock}
docker run --rm --network none --entrypoint bash \
  -v "${VLLM_WS}:/vllm-workspace:ro" \
  -v "${MOCK_PKG}:/pkg:ro" \
  -v "${E}:/work" \
  -e MOCK_VLLM_ASCEND_SRC=/vllm-workspace/vllm-ascend \
  -e CUST_OPAPI=/vllm-workspace/vllm-ascend/csrc/build/libcust_opapi.so \
  -e DEFAULT_OPAPI=/usr/local/Ascend/cann-9.0.1/aarch64-linux/lib64/libopapi.so \
  -e MOCK_CANN=/usr/local/Ascend/cann-9.0.1/aarch64-linux \
  -e MOCK_PY=/usr/local/python3.12.13 \
  "$IMG" -lc '
set -e
W=/work/mock_patch
mkdir -p $W/fake_libtorch_npu $W/fake_libascendcl $W/fake_libopapi $W/vllm_ascend_C_meta
P=/pkg/mock-runtime/mock_packages
echo "== fake_libtorch_npu =="
cp -f $P/fake_libtorch_npu/fake_torch_npu_shim.c $P/fake_libtorch_npu/build.sh $W/fake_libtorch_npu/
bash $W/fake_libtorch_npu/build.sh 2>&1 | tail -2
echo "== fake_libascendcl =="
cp -f $P/fake_libascendcl/fake_ascendcl.c $P/fake_libascendcl/build.sh $P/fake_libascendcl/mock_acl_header.h $W/fake_libascendcl/
bash $W/fake_libascendcl/build.sh 2>&1 | tail -3
echo "== fake_libopapi =="
cp -f $P/fake_libopapi/gen_fake_opapi.py $P/fake_libopapi/build.sh $P/fake_libopapi/fake_opapi_semantics.c $W/fake_libopapi/
bash $W/fake_libopapi/build.sh 2>&1 | tail -6
echo "== vllm_ascend_C_meta =="
cp -f $P/vllm_ascend_C_meta/build.sh $P/vllm_ascend_C_meta/gen_dual_key_bridge.py $P/vllm_ascend_C_meta/dual_key_bridge.cpp $W/vllm_ascend_C_meta/
bash $W/vllm_ascend_C_meta/build.sh 2>&1 | tail -8
echo "== fake vendor tree =="
mkdir -p $W/fake_opp/op_api/lib $W/fake_opp/vendors/mock/op_api/lib
cp -f $W/fake_libopapi/libcust_opapi.so $W/fake_opp/op_api/lib/
cp -f $W/fake_libopapi/libcust_opapi.so $W/fake_opp/vendors/mock/op_api/lib/
printf "load_priority=mock\n" > $W/fake_opp/vendors/config.ini
echo "== artifacts =="
ls -la $W/fake_libtorch_npu/libtorch_npu.so $W/fake_libascendcl/libascendcl.so $W/fake_libopapi/libcust_opapi.so $W/vllm_ascend_C_meta/libvllm_ascend_C.so
' 2>&1 | tail -30
