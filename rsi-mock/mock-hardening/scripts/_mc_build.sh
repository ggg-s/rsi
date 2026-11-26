#!/bin/bash
# 批次0 装配（容器内，v2）：官方 skbuild 路径重编 mooncake 通用版
# 目标：pip install --target 独立目录 -> engine/store 模块 -> MC_FORCE_TCP initialize
# 不覆盖 site-packages 的 -npu wheel
set +e
cd /mock_910b/_mc_build 2>/dev/null || { mkdir -p /mock_910b/_mc_build && cd /mock_910b/_mc_build; }

SRC=/mock_910b/mooncake_src
INST=/mock_910b/_mc_build/skb_install
DEPS=/mock_910b/_mc_deps
LOG=/mock_910b/_mc_build/mc_build2.log
# 可覆盖：MC_WITH_STORE=ON 批量次1 层1 store 家族需要补 mooncake.store 模块
MC_WITH_STORE="${MC_WITH_STORE:-OFF}"

echo "===== 0. env baseline ====="
python3 --version; g++ --version | head -1
nproc=$(nproc); echo "nproc=$nproc"

echo "===== 1. yalantinglibs 离线源（必须已就位） ====="
ls $DEPS/yalantinglibs/CMakeLists.txt 2>&1 | head -1

echo "===== 2. apt 依赖补全（官方 dependencies.sh 全清单缺装才装） ====="
NEED=""
for p in libgoogle-glog-dev libjsoncpp-dev libyaml-cpp-dev libasio-dev libboost-all-dev libssl-dev libunwind-dev libnuma-dev libibverbs-dev liburing-dev libjemalloc-dev libmsgpack-dev libzmq3-dev libzstd-dev libcurl4-openssl-dev libgrpc-dev libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc libhiredis-dev libxxhash-dev pkg-config patchelf; do
  dpkg -s $p >/dev/null 2>&1 || NEED="$NEED $p"
done
if [ -n "$NEED" ]; then
  echo "installing:$NEED"
  apt-get update -qq >/dev/null 2>&1
  apt-get install -y -qq $NEED >>$LOG 2>&1
  echo "apt rc=$?"
else
  echo "all apt deps present"
fi

echo "===== 3. scikit-build-core 探测（build-system 依赖） ====="
pip3 show scikit-build-core 2>/dev/null | head -2 || echo "not installed (pip will fetch)"

echo "===== 4. pip install --target 独立目录（官方 skbuild） ====="
rm -rf $INST
export FETCHCONTENT_SOURCE_DIR_YALANTINGLIBS=$DEPS/yalantinglibs
pip3 install --no-deps --target $INST \
  --config-settings=cmake.define.USE_ASCEND_DIRECT=OFF \
  --config-settings=cmake.define.USE_ASCEND=OFF \
  --config-settings=cmake.define.USE_CUDA=OFF \
  --config-settings=cmake.define.USE_UBSHMEM=OFF \
  --config-settings=cmake.define.BUILD_BENCHMARK=OFF \
  --config-settings=cmake.define.BUILD_UNIT_TESTS=OFF \
  --config-settings=cmake.define.BUILD_EXAMPLES=OFF \
  --config-settings=cmake.define.WITH_STORE=$MC_WITH_STORE \
  --config-settings=cmake.define.WITH_TE=ON \
  $SRC >$LOG 2>&1
PIP_RC=$?
echo "pip rc=$PIP_RC"
tail -40 $LOG | grep -iE "error|warning|building|copying|success|saved|Failure" | head -25

echo "===== 5. 装配产物核对 ====="
ls $INST/mooncake/ 2>/dev/null | grep -E "\.so$|\.py$" | head -40
echo "--- require 模块检查 ---"
REQUIRE_MODULE="engine"
if [ "$MC_WITH_STORE" = "ON" ]; then REQUIRE_MODULE="store"; fi
ls $INST/mooncake/${REQUIRE_MODULE}*.so >/dev/null 2>&1
REQ_OK=$?
echo "$REQUIRE_MODULE module present rc=$REQ_OK"
if [ $REQ_OK -ne 0 ] || [ $PIP_RC -ne 0 ]; then
  echo "BUILD FAILED: module=$REQUIRE_MODULE pip_rc=$PIP_RC (see $LOG)"
  exit 1
fi
echo "===== BUILD OK DONE ====="
