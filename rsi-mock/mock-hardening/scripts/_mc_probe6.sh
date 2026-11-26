#!/bin/bash
# 批次0 探测门-6：wheel 元数据 + 容器编译能力
set +e
echo "===== 1. mooncake wheel dist-info / 版本戳 ====="
ls -d /usr/local/python3.12.13/lib/python3.12/site-packages/mooncake* 2>/dev/null
find /usr/local/python3.12.13/lib/python3.12/site-packages -maxdepth 1 -iname "*mooncake*dist-info*" -o -maxdepth 1 -iname "mooncake*egg-info*" 2>/dev/null
cat /usr/local/python3.12.13/lib/python3.12/site-packages/mooncake-*.dist-info/METADATA 2>/dev/null | head -20

echo "===== 2. MC_FORCE_TCP 字符串是否在 wheel 二进制里 ====="
strings /usr/local/python3.12.13/lib/python3.12/site-packages/mooncake/engine.so 2>/dev/null | grep -i "MC_FORCE_TCP\|MC_FORCE_SHM\|installTransport\|AscendDirectTransport" | head -10

echo "===== 3. 编译能力（g++/cmake/python dev/make）====="
which g++ cmake make 2>/dev/null; g++ --version 2>&1 | head -1; cmake --version 2>&1 | head -1
ls /usr/include/pybind11 2>/dev/null | head -2
python3-config --includes 2>/dev/null
echo "is aarch64 PYTHON pure source build possible: $(ls /usr/local/python3.12.13/lib/python3.12/site-packages 2>/dev/null | wc -l) pkgs"

echo "===== 4. 199 真机/容器里是否有非 -npu 通用 mooncake wheel（生产在 210）====="
find /usr/local/python3.12.13/lib/python3.12/site-packages -maxdepth 1 -iname "mooncake*" 2>/dev/null

echo "===== 5. 本机归档 lib/mooncake*（早期调研副本）====="
ls -la /mock_910b/lib/ 2>/dev/null | grep -i moon
find /mock_910b -maxdepth 3 -iname "mooncake*" -name "*.so" 2>/dev/null | head

echo "===== DONE ====="
