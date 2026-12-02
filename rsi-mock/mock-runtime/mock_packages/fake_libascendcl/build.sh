#!/bin/bash
# 编译假 libascendcl.so（A3）。纯 C，无需 C++ 运行时。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libascendcl.so fake_ascendcl.c
echo "built: $(pwd)/libascendcl.so"

echo "--- 导出符号自检（7 个必需符号子集）---"
REQUIRED_SYMS=(
    aclrtMemcpyAsync
    aclrtMemcpyBatchAsync
    aclGetDeviceCapability
    aclrtGetDevice
    aclrtLaunchHostFunc
    aclrtGetDeviceInfo
    aclrtHostGetDevicePointer
)
for sym in "${REQUIRED_SYMS[@]}"; do
    if ! nm -D --defined-only libascendcl.so | grep -qE "[Tt] ${sym}$"; then
        echo "FAIL: 缺必需符号 ${sym}" >&2
        exit 1
    fi
done
echo "OK: ${#REQUIRED_SYMS[@]} 个必需符号齐备"