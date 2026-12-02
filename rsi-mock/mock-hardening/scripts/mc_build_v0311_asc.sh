#!/bin/bash
# v0.3.11.post1 重编 asc 档 —— C48 基线同步（官方两段式：cmake build + build_wheel.sh NPU_BUILD=1）
# 与 release-npu.yaml 对齐，差异仅 mock 容器无 go/rust 的降级 + mock 3 放宽：
#   -fno-lto / --allow-shlib-undefined / -lascend_hal（假 hal，LDFLAGS）
set +e
TOOLKIT=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux
FAKE=/mock_910b/_cann_fake/lib64
SRC=/mock_910b/mooncake_src_v0311
cd $SRC || exit 99

# 清除上次误复制的 0.3.12 scikit-build pyproject（0.3.11 仓原貌无根 pyproject）
rm -f pyproject.toml
rm -rf build dist-v0311 mooncake-wheel/dist-v0311 mooncake-wheel/repaired_wheels_3.12

# fake yalantinglibs Config：0.3.11 monorepo common.cmake:409 find_package(REQUIRED) 无条件，
# 但该库仅 TENT（USE_TENT 默认 OFF）引用、无任何 target 链接 —— mock asc 档不跑 TENT，
# 用最小 Config 满足 configure（差异记录在档，不参与 ascend 直传面控制流）。
FAKE_YLT=/mock_910b/_mc_build/fake_pkg
YLT_INC=/mock_910b/_mc_deps/yalantinglibs/include
mkdir -p $FAKE_YLT/lib/cmake/yalantinglibs
cat > $FAKE_YLT/lib/cmake/yalantinglibs/yalantinglibsConfig.cmake << 'EOF'
# fake yalantinglibs Config (mock asc 档)
# 0.3.11 monorepo 有 6 处 target_link_libraries(... yalantinglibs::yalantinglibs)
# （src/CMakeLists:59 + transport/CMakeLists:6 + rpc_communicator:10 + tcp_transport:8
#  在默认启用编译路径；tent/src/CMakeLists:91/93 + metrics/rpc 属 TENT 默认 OFF）。
# find_package(yalantinglibs CONFIG REQUIRED) 无条件触发；mock asc 档不跑 TENT/tcp/rpc，
# 仅需提供同名 IMPORTED target 满足链接解析；include 指向容器内真 yalantinglibs 源码树。
set(yalantinglibs_FOUND TRUE)
if(NOT TARGET yalantinglibs::yalantinglibs)
  add_library(yalantinglibs::yalantinglibs INTERFACE IMPORTED)
  set_target_properties(yalantinglibs::yalantinglibs PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "/mock_910b/_mc_deps/yalantinglibs/include")
endif()
EOF

# pybind11：0.3.11 monorepo 用 submodule（git archive 不含→空目录），mirror clone 实测
# 挂死（pipe_wait >2min）⟹ 弃 submodule 源码，用容器已装 pip pybind11（含完整 cmake
# config + pybind11_add_module）⟹ 见下方 sed：root CMakeLists add_subdirectory 改
# find_package(pybind11 REQUIRED CONFIG)（编译面适配，不改 L0~L3 控制流）。
rm -rf $SRC/extern/pybind11

# ASIO：standalone asio 完整 vendored 树在 yalantinglibs（之前 0.3.12 build 拉过 _mc_deps）
ASIO_INC=/mock_910b/_mc_deps/yalantinglibs/include/ylt/thirdparty
ls $ASIO_INC/asio/impl/src.hpp

# pybind11：0.3.11 monorepo 用 submodule（git archive 不含，mirror clone 挂死）。
# 容器已装 pip pybind11（含完整 cmake 配置）→ 把 root CMakeLists 的
# add_subdirectory(extern/pybind11) 改为 find_package(pybind11 CONFIG REQUIRED)
# （编译面适配，仅影响绑定层构建入口，不改 L0~L3 控制流；pybind11_add_module
#  由 config 包提供，tent 源码已示范同款兼容路径）。
sed -i 's|add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11)|find_package(pybind11 REQUIRED CONFIG)|' $SRC/CMakeLists.txt
grep -n "find_package(pybind11 REQUIRED CONFIG)" $SRC/CMakeLists.txt

echo "=== [V0311] cmake configure start $(date) ==="
cmake -S . -B build \
  -DUSE_ASCEND_DIRECT=ON -DUSE_CUDA=OFF -DWITH_EP=OFF -DWITH_STORE=ON \
  -DUSE_HTTP=OFF -DUSE_ETCD=OFF -DSTORE_USE_ETCD=OFF -DWITH_STORE_RUST=OFF \
  -DBUILD_UNIT_TESTS=OFF \
  -DASCEND_INCLUDE_DIR=$TOOLKIT/include -DASCEND_LIB_DIR=$TOOLKIT/lib64 \
  -DCMAKE_CXX_FLAGS="-I$TOOLKIT/include -I$YLT_INC -I$YLT_INC/ylt/thirdparty -I$YLT_INC/ylt/standalone -fno-lto" \
  -DCMAKE_C_FLAGS="-I$TOOLKIT/include -I$YLT_INC -I$YLT_INC/ylt/thirdparty -I$YLT_INC/ylt/standalone -fno-lto" \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
  -DCMAKE_MODULE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$FAKE_YLT \
  -Dpybind11_DIR=/usr/local/python3.12.13/lib/python3.12/site-packages/pybind11/share/cmake/pybind11 \
  -DASIO_INCLUDE_DIR=$ASIO_INC \
  > /mock_910b/_mc_build/cmake_v0311_configure.log 2>&1
rc1=$?
echo "=== [V0311] cmake configure rc=$rc1 $(date) ==="
tail -25 /mock_910b/_mc_build/cmake_v0311_configure.log
if [ $rc1 -ne 0 ]; then echo "CTRL_MC_V0311_CFG=$rc1"; exit $rc1; fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_jobs.sh"
JOBS="$(detect_build_jobs "${MC_JOBS:-}")"
echo "=== [V0311] cmake build (-j${JOBS}) start $(date) ==="
cmake --build build -j"${JOBS}" > /mock_910b/_mc_build/cmake_v0311_build.log 2>&1
rc2=$?
echo "=== [V0311] cmake build rc=$rc2 $(date) ==="
tail -30 /mock_910b/_mc_build/cmake_v0311_build.log
if [ $rc2 -ne 0 ]; then echo "CTRL_MC_V0311_BUILD=$rc2"; exit $rc2; fi

echo "--- 关键产物 ---"
ls -la build/mooncake-transfer-engine/src/transport/ascend_transport/ascend_transport.so 2>/dev/null
ls -la build/mooncake-integration/engine.*.so 2>/dev/null
ls -la build/mooncake-common/libasio.so 2>/dev/null
ls -la build/mooncake-store/src/libmooncake_store.so 2>/dev/null
ls -la build/mooncake-store/src/mooncake_master 2>/dev/null
ls -la build/mooncake-transfer-engine/src/libtransfer_engine.so 2>/dev/null

# 3) 官方 wheel 打包（NPU_BUILD=1 → 包名 mooncake-transfer-engine-npu）
export LD_LIBRARY_PATH=$FAKE:$TOOLKIT/lib64:$LD_LIBRARY_PATH
export LDFLAGS="-L$FAKE -lascend_hal"
echo "=== [V0311] build_wheel start $(date) ==="
NPU_BUILD=1 PYTHON_VERSION=3.12 OUTPUT_DIR=dist-v0311 ./scripts/build_wheel.sh \
  > /mock_910b/_mc_build/wheel_v0311_build.log 2>&1
rc3=$?
echo "=== [V0311] build_wheel rc=$rc3 $(date) ==="
tail -40 /mock_910b/_mc_build/wheel_v0311_build.log
echo "--- wheel 产物 ---"
ls -la mooncake-wheel/dist-v0311/ 2>/dev/null
ls -la mooncake-wheel/repaired_wheels_3.12/ 2>/dev/null
echo "CTRL_MC_V0311_ALL=$rc3"
