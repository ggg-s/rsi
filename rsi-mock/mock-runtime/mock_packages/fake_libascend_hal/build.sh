#!/bin/bash
# 编译假 libascend_hal.so（B16，v0.30 适配）。纯 C，无需 C++ 运行时。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O2 -Wall -Wextra -Wl,-soname,libascend_hal.so \
    -o libascend_hal.so fake_ascend_hal.c
echo "built: $(pwd)/libascend_hal.so"

echo "--- SONAME ---"
readelf -d libascend_hal.so | grep SONAME
echo "--- 导出符号 ---"
nm -D --defined-only libascend_hal.so | grep -E "halGetDevice"
