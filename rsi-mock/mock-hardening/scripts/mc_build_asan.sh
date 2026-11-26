#!/bin/bash
# mooncake ASan 档构建（容器内执行）—— 只插桩 mooncake 自身库，不碰 fake CANN
#
# 目的（主人 2026-11-05 [id:6fi4l3]）：**默认开 ASan**，由测试层级决定是否生效——
#   查 mooncake 层问题（MOCK_USE_ASC_DIRECT=1）时带 ASan；测 vLLM 上层时可关。
#
# ★为什么单独一个构建目录（_mc_build_asan）而不复用 _mc_build：
#   ASan 与 gcov 是两套互斥插桩（都改 CMAKE_CXX_FLAGS），同一 build 目录来回切会
#   留下混编对象文件（部分带 -fsanitize、部分不带）⟹ 链接期符号不一致 / 运行期假阳性。
#   故 ASan 独立目录，与 _mc_build（常态）、_mc_build_gcov（gcov 档）三者并列。
#
# ★只插桩 mooncake 自身（主人选定）：fake CANN 库（libascendcl 等）**不重编**，
#   直接用现成的。风险已知：问题若发生在「mooncake 调 fake 库」的跨界内存操作上
#   （如 fake 的 memcpy 越界），ASan 看不到——这是主人明确接受的取舍。
#
# ★不影响别人（三条边界，2026-11-05 实测确认）：
#   ① 构建产物只在容器 /mock_910b/_mc_build_asan/（宿主 /home/mock_910b/ 下零 _mc_build*）
#   ② 运行期靠 start_common.sh 的 PYTHONPATH/LD_LIBRARY_PATH 前置才命中；不设开关走
#      Python mock，完全不加载这些库
#   ③ **绝不写 site-packages/mooncake/**（那是容器内共享位置；装/还原由
#      _cov_asan_install.sh 管，且只动 skb_install_asc）
#
# 用法（容器内）:
#   bash /mock_910b/scripts/mc_build_asan.sh [src_dir] [build_dir]
#     默认 src=/mock_910b/mooncake_src_v0311  build=/mock_910b/_mc_build_asan
set -uo pipefail

SRC="${1:-/mock_910b/mooncake_src_v0311}"
BUILD="${2:-/mock_910b/_mc_build_asan}"
TOOLKIT=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux
YLT_INC=/mock_910b/_mc_deps/yalantinglibs/include
ASIO_INC="$YLT_INC/ylt/thirdparty"
FAKE_YLT=/mock_910b/_mc_build/fake_pkg

echo "==== [ASAN] src=${SRC} build=${BUILD} $(date) ===="
[ -d "${SRC}" ] || { echo "[ASAN] FAIL：源码目录不存在 ${SRC}"; exit 1; }

# ---- ASan 编译/链接选项 ----
#   -fsanitize=address       : 主开关
#   -fno-omit-frame-pointer  : 让 ASan 能给出可读栈回溯（否则栈帧被优化掉）
#   -g                       : 保留调试符号（报告里能定位到行）
#   ★优化级别交给 CMAKE_BUILD_TYPE=Debug（自带 -O0）。
#     踩过的坑：初版写 CMAKE_BUILD_TYPE=RelWithDebInfo 并在 FLAGS 里加 -O1，
#     但 CMake 会把 RelWithDebInfo 的 `-O2 -g -DNDEBUG` **追加在后面**，
#     实际生效的是 -O2（compile_commands 实测），-O1 被覆盖 ⟹ 内联削弱检测精度。
#     改 Debug 后不再有高位 -O 覆盖；-DNDEBUG 也随之消失（assert 保留，更利于发现问题）。
#   ASAN_LINK 同时给 shared/module/exe 链接期，确保 libasan 被 DT_NEEDED 带上。
ASAN_FLAGS="-fsanitize=address -fno-omit-frame-pointer -g"
ASAN_LINK="-fsanitize=address"

# ★★并行度（2026-11-05 实测踩坑）：**不要用 `$(nproc)`**。
#   实测容器里 `nproc` 返回值不稳定（同一容器两次调用分别得 1 和 192），
#   第一次构建就因此以 `-j1` 单线程跑了 15 分钟。改为显式读 `/proc/cpuinfo`
#   的 CPU 数（容器 cpuset 0-191 全开、cpu.cfs_quota=-1 无限制）。
JOBS="${ASAN_JOBS:-$(grep -c ^processor /proc/cpuinfo 2>/dev/null || echo 8)}"
[ "${JOBS}" -ge 1 ] 2>/dev/null || JOBS=8
echo "[ASAN] 并行度 JOBS=${JOBS}（显式读取 /proc/cpuinfo，不用不可靠的 nproc）"

mkdir -p "${BUILD}"

# ---- 复用常态构建的 fake yalantinglibs Config（0.3.11 configure 强制 find_package）----
if [ ! -f "${FAKE_YLT}/lib/cmake/yalantinglibs/yalantinglibsConfig.cmake" ]; then
  echo "[ASAN] WARN：${FAKE_YLT} 缺 fake yalantinglibs Config，尝试从 _mc_build 复制"
  if [ -d /mock_910b/_mc_build/fake_pkg ]; then
    echo "[ASAN] 已存在 fake_pkg，但缺 Config 文件 —— 请先跑一次 mc_build_v0311_asc.sh"
  fi
fi

echo "==== [ASAN] cmake configure start $(date) ===="
cmake -S "${SRC}" -B "${BUILD}" \
  -DUSE_ASCEND_DIRECT=ON -DUSE_CUDA=OFF -DWITH_EP=OFF -DWITH_STORE=ON \
  -DUSE_HTTP=OFF -DUSE_ETCD=OFF -DSTORE_USE_ETCD=OFF -DWITH_STORE_RUST=OFF \
  -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF \
  -DASCEND_INCLUDE_DIR="${TOOLKIT}/include" -DASCEND_LIB_DIR="${TOOLKIT}/lib64" \
  -DCMAKE_CXX_FLAGS="-I${TOOLKIT}/include -I${YLT_INC} -I${YLT_INC}/ylt/thirdparty -I${YLT_INC}/ylt/standalone -fno-lto ${ASAN_FLAGS}" \
  -DCMAKE_C_FLAGS="-I${TOOLKIT}/include -I${YLT_INC} -I${YLT_INC}/ylt/thirdparty -I${YLT_INC}/ylt/standalone -fno-lto ${ASAN_FLAGS}" \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined ${ASAN_LINK}" \
  -DCMAKE_MODULE_LINKER_FLAGS="-Wl,--allow-shlib-undefined ${ASAN_LINK}" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined ${ASAN_LINK}" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_PREFIX_PATH="${FAKE_YLT}" \
  -Dpybind11_DIR=/usr/local/python3.12.13/lib/python3.12/site-packages/pybind11/share/cmake/pybind11 \
  -DASIO_INCLUDE_DIR="${ASIO_INC}" \
  > "${BUILD}/cmake_configure.log" 2>&1
rc=$?
echo "==== [ASAN] configure rc=${rc} $(date) ===="
tail -20 "${BUILD}/cmake_configure.log"
if [ "${rc}" -ne 0 ]; then echo "CTRL_ASAN_CFG=${rc}"; exit "${rc}"; fi

echo "==== [ASAN] cmake build start $(date) ===="
cmake --build "${BUILD}" -j"${JOBS}" > "${BUILD}/cmake_build.log" 2>&1
rc=$?
echo "==== [ASAN] build rc=${rc} $(date) ===="
tail -30 "${BUILD}/cmake_build.log"
if [ "${rc}" -ne 0 ]; then echo "CTRL_ASAN_BUILD=${rc}"; exit "${rc}"; fi

# ---- 产物核验：必须能看到 __asan_ 符号，否则说明插桩没生效 ----
echo
echo "==== [ASAN] 产物核验（__asan_ 符号数应为正）===="
ok=0; bad=0
for f in "${BUILD}/mooncake-transfer-engine/src/libtransfer_engine.so" \
         "${BUILD}/mooncake-transfer-engine/src/transport/ascend_transport/ascend_transport.so" \
         "${BUILD}/mooncake-integration/engine.cpython-312-aarch64-linux-gnu.so" \
         "${BUILD}/mooncake-store/src/libmooncake_store.so" \
         "${BUILD}/mooncake-common/libasio.so" \
         "${BUILD}/mooncake-common/src/libmooncake_common.so"; do
  if [ -f "$f" ]; then
    n=$(nm -D "$f" 2>/dev/null | grep -c __asan_)
    printf "  asan_syms=%-5s %s\n" "${n}" "${f#${BUILD}/}"
    if [ "${n}" -gt 0 ]; then ok=$((ok+1)); else bad=$((bad+1)); fi
  else
    echo "  MISSING  ${f#${BUILD}/}"; bad=$((bad+1))
  fi
done
echo "插桩成功 ${ok} 个，异常 ${bad} 个"
echo "CTRL_ASAN_ALL=$([ ${bad} -eq 0 ] && echo 0 || echo 1)"
[ ${bad} -eq 0 ] || exit 1
