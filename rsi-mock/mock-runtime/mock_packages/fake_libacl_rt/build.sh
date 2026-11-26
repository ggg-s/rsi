#!/bin/bash
# 编译假 libacl_rt.so（D2）。纯 C，无需 C++ 运行时。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libacl_rt.so fake_acl_rt.c
echo "built: $(pwd)/libacl_rt.so"

echo "--- 导出符号（期望 4 个）---"
nm -D --defined-only libacl_rt.so | grep -E "aclrtMalloc|aclrtFree|aclrtMallocAlign32|aclrtGetMemInfo"

n=0
for sym in aclrtMalloc aclrtFree aclrtMallocAlign32 aclrtGetMemInfo; do
    if ! nm -D --defined-only libacl_rt.so | grep -qE "[Tt] ${sym}$"; then
        echo "FAIL: 缺符号 ${sym}" >&2
        exit 1
    fi
    n=$((n + 1))
done
echo "--- 符号计数: $n ---"
if [ "$n" -ne 4 ]; then
    echo "FAIL: 期望 4 个符号，实际 $n" >&2
    exit 1
fi
echo "OK: 4 符号齐备"