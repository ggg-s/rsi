#!/bin/bash
# 0.3.11.post1 asc 档增量重编 + wheel + 装配（B3-05 毒化/还原两阶段复用）
# 只重编受影响目标（毒化改 sync_transfer_executor.cpp → 重编该文件 + 重链
# ascend_transport.so → libtransfer_engine.so → engine.so/store.so），不清 build。
# 然后 build_wheel.sh 重打包 dist-v0311 wheel → 装配 skb_install_asc。
set -e
TOOLKIT=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux
FAKE=/mock_910b/_cann_fake/lib64
SRC=/mock_910b/mooncake_src_v0311
cd $SRC || { echo "SRC_MISS"; exit 1; }

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_jobs.sh"
JOBS="$(detect_build_jobs "${MC_JOBS:-}")"
echo "==== [V0311-REBUILD] cmake build (增量, -j${JOBS}) start $(date) ===="
cmake --build build -j"${JOBS}" > /mock_910b/_mc_build/rebuild_v0311_build.log 2>&1
RC1=$?
echo "cmake rebuild rc=$RC1 $(date)"
tail -8 /mock_910b/_mc_build/rebuild_v0311_build.log
[ $RC1 -ne 0 ] && { echo "REBUILD_CMAKE_FAIL=$RC1"; exit $RC1; }

echo "==== [V0311-REBUILD] build_wheel start $(date) ===="
export LD_LIBRARY_PATH=$FAKE:$TOOLKIT/lib64:$LD_LIBRARY_PATH
export LDFLAGS="-L$FAKE -lascend_hal"
rm -rf mooncake-wheel/dist-v0311 mooncake-wheel/repaired_wheels_3.12
set +e
NPU_BUILD=1 PYTHON_VERSION=3.12 OUTPUT_DIR=dist-v0311 ./scripts/build_wheel.sh \
  > /mock_910b/_mc_build/rebuild_v0311_wheel.log 2>&1
RC2=$?
set -e
echo "wheel rc=$RC2 $(date)（auditwheel repair 段 patchelf<0.14.5 失败属预期非致命，以 bdist 产物为准）"
ls -la mooncake-wheel/dist-v0311/ 2>/dev/null
# 判据 = dist bdist wheel 在场（repair 在 bdist 之后；0.3.11 mock 自用不需 manylinux repair）
if [ ! -f mooncake-wheel/dist-v0311/mooncake_transfer_engine_npu-0.3.11.post1-cp312-cp312-manylinux_2_35_aarch64.whl ]; then
  echo "DIST_WHEEL_MISS"; exit 1
fi

echo "==== [V0311-REBUILD] assemble skb_install_asc $(date) ===="
bash /mock_910b/_mc_build/mc_assemble_v0311.sh
echo "REBUILD_V0311_ALL_OK"
