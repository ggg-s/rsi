#!/bin/bash
# 编译假 libhccl.so（E1/E2）。纯 C，6 符号。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -o libhccl.so fake_hccl.c
echo "built: $(pwd)/libhccl.so"

echo "--- 导出符号（期望 6 个）---"
nm -D --defined-only libhccl.so | grep -E "HcclGetErrorString|HcclGetRootInfo|HcclCommInitRootInfo|HcclAllReduce|HcclBroadcast|HcclCommDestroy"

n=$(nm -D --defined-only libhccl.so | grep -cE "HcclGetErrorString|HcclGetRootInfo|HcclCommInitRootInfo|HcclAllReduce|HcclBroadcast|HcclCommDestroy")
if [ "$n" -ne 6 ]; then echo "FAIL: 期望 6 个符号，实际 $n" >&2; exit 1; fi
echo "OK: 6 符号齐备"