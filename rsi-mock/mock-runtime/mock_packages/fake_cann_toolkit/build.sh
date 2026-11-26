#!/bin/bash
# batch3 假 CANN toolkit 构建（容器内 run）—— 用**真实** CANN toolkit 头编译，
# 产物落到独立目录 /mock_910b/_cann_fake/lib64/（LD_LIBRARY_PATH 前置替换），
# 不覆盖、不污染真实 /usr/local/Ascend 布局。
#
# 产物：
#   libascendcl.so     —— 承接 aclrt*（复用 ../fake_libascendcl/fake_ascendcl.c）
#   libmetadef.so      —— ge::AscendString（真实头精确 shape）
#   libllm_datadist.so —— adxl::AdxlEngine（AscendDirectTransport 的 ADXL 假实现，
#                         TCP-loopback 真字节搬运 + 异步状态机全保留）
set -euo pipefail
cd "$(dirname "$0")"
TOOLKIT=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux
REAL_INC="$TOOLKIT/include"
OUT=/mock_910b/_cann_fake/lib64
mkdir -p build "$OUT"

MC_INC=/mock_910b/mooncake_src/mooncake-transfer-engine/include
FAKE_INC="$(pwd)/include"   # 只含修正版 transport/.../adxl_compat.h

# 1. fake libascendcl.so（纯手写签名、不 include 头，无需 -I）
echo "=== build libascendcl.so ==="
gcc -shared -fPIC -O2 -Wall -o build/libascendcl.so ../fake_libascendcl/fake_ascendcl.c
cp build/libascendcl.so "$OUT/"

# 2. fake libmetadef.so（ge::AscendString，真实头 shape）
echo "=== build libmetadef.so ==="
g++ -std=c++14 -shared -fPIC -O2 -I"$REAL_INC" -o build/libmetadef.so fake_metadef.cpp \
    -Wl,-soname,libmetadef.so
cp build/libmetadef.so "$OUT/"

# 3. fake libllm_datadist.so（adxl::AdxlEngine）
#    FAKE_INC 首位：命中修正版 adxl_compat.h；acl/graph/ascend_string 走真实 REAL_INC
echo "=== build libllm_datadist.so ==="
g++ -std=c++17 -shared -fPIC -O2 -I"$FAKE_INC" -I"$REAL_INC" -I"$MC_INC" \
    -o build/libllm_datadist.so fake_adxl.cpp -Wl,-soname,libllm_datadist.so -pthread
cp build/libllm_datadist.so "$OUT/"

echo "=== fake libs in $OUT ==="
ls -la "$OUT"
echo "=== exported symbols ==="
for f in libascendcl libmetadef libllm_datadist; do
    echo "--- $f ---"
    nm -D --defined-only "$OUT/$f.so" | grep -cE " T "
done
echo "=== 真实 toolkit lib64 mtime 快照（应未被触碰） ==="
ls -la "$TOOLKIT/lib64" | grep -E "libascendcl|libmetadef|libllm_datadist" || true
echo "OK"
