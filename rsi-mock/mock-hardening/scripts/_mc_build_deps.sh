#!/bin/bash
# 批次0 装配：探测源码重编通用版所需依赖缺口
set +e
echo "===== pybind11 ====="
python3 -c "import pybind11; print('pybind11', pybind11.__version__, pybind11.get_include())" 2>&1
ls /usr/include/pybind11/pybind11.h 2>&1
echo "===== glog ====="
ls /usr/include/glog/logging.h 2>&1; ldconfig -p 2>/dev/null | grep libglog | head -2
echo "===== gflags ====="
ls /usr/include/gflags/gflags.h 2>&1
echo "===== yaml-cpp ====="
ls /usr/include/yaml-cpp/yaml.h 2>&1
echo "===== jsoncpp ====="
ls /usr/include/jsoncpp/json/json.h 2>&1
echo "===== yalantinglibs ====="
find /usr/include -maxdepth 2 -name "ylt" -type d 2>/dev/null | head -2
echo "===== asio ====="
ls /usr/include/asio.hpp 2>&1
echo "===== ibverbs ====="
ls /usr/include/infiniband/verbs.h 2>&1; ldconfig -p 2>/dev/null | grep libibverbs | head -2
echo "===== nlohmann json ====="
find /usr/include -maxdepth 3 -path "*nlohmann/json.hpp" 2>/dev/null | head -1
echo "===== gtest (可选) ====="
ls /usr/include/gtest/gtest.h 2>&1
echo "===== apt 可用性 ====="
which apt-get 2>&1
echo "===== DONE ====="
