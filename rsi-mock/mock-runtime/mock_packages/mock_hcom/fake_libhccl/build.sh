#!/bin/bash
# 编译假 libhccl.so（E1/E2）。纯 C，6 符号。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libhccl.so fake_hccl.c
echo "built: $(pwd)/libhccl.so"

echo "--- 导出符号自检（6 个必需符号子集）---"
REQUIRED_SYMS=(
    HcclGetErrorString
    HcclGetRootInfo
    HcclCommInitRootInfo
    HcclAllReduce
    HcclBroadcast
    HcclCommDestroy
)
for sym in "${REQUIRED_SYMS[@]}"; do
    if ! nm -D --defined-only libhccl.so | grep -qE "[Tt] ${sym}$"; then
        echo "FAIL: 缺必需符号 ${sym}" >&2
        exit 1
    fi
done
echo "OK: ${#REQUIRED_SYMS[@]} 个必需符号齐备"