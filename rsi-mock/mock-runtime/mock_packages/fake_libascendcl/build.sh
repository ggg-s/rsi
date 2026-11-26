#!/bin/bash
# 编译假 libascendcl.so（A3）。纯 C，无需 C++ 运行时。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libascendcl.so fake_ascendcl.c
echo "built: $(pwd)/libascendcl.so"

echo "--- 导出符号（期望 7 个）---"
nm -D --defined-only libascendcl.so | grep -E "aclrtMemcpyAsync|aclrtMemcpyBatchAsync|aclGetDeviceCapability|aclrtGetDevice|aclrtLaunchHostFunc"

n=$(nm -D --defined-only libascendcl.so | grep -cE "aclrtMemcpyAsync|aclrtMemcpyBatchAsync|aclGetDeviceCapability|aclrtGetDevice|aclrtLaunchHostFunc|aclrtGetDeviceInfo|aclrtHostGetDevicePointer")
echo "--- 符号计数: $n ---"
if [ "$n" -ne 7 ]; then
    echo "FAIL: 期望 7 个符号，实际 $n" >&2
    exit 1
fi
echo "OK: 7 符号齐备"