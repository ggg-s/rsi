#!/bin/bash
# 编译假 libacl_rt.so（D2）。纯 C，无需 C++ 运行时。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libacl_rt.so fake_acl_rt.c
echo "built: $(pwd)/libacl_rt.so"

echo "--- 导出符号自检（4 个必需符号子集）---"
REQUIRED_SYMS=(aclrtMalloc aclrtFree aclrtMallocAlign32 aclrtGetMemInfo)
for sym in "${REQUIRED_SYMS[@]}"; do
    if ! nm -D --defined-only libacl_rt.so | grep -qE "[Tt] ${sym}$"; then
        echo "FAIL: 缺必需符号 ${sym}" >&2
        exit 1
    fi
done
echo "OK: ${#REQUIRED_SYMS[@]} 个必需符号齐备"