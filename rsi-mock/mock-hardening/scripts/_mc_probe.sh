#!/bin/bash
# mock_910b 批次0 探测门：容器内真 mooncake 可用性探测（只读）
# 用途：§0.1 决策门 —— import mooncake.engine 崩不崩 / ldd 依赖 / 现成 wheel / libibverbs
# 用法：docker exec mock-dsv4-mvp bash /mock_910b/scripts/_mc_probe.sh
set +e
echo "===== 1. 系统环境 ====="
uname -m
python3 --version 2>&1
cat /etc/os-release 2>/dev/null | head -2

echo "===== 2. libibverbs（rdma-core，engine.so 硬依赖）====="
ldconfig -p 2>/dev/null | grep -E "ibverbs|rdma" | head
ls -l /usr/lib*/libibverbs* 2>/dev/null | head
ls -l /usr/lib*/librdmacm* 2>/dev/null | head

echo "===== 3. 现成 mooncake Python 包 ====="
python3 - <<'PYEOF'
import sys
print("python:", sys.executable)
try:
    import mooncake
    print("mooncake.__file__:", getattr(mooncake, "__file__", None))
    print("mooncake dir:", [x for x in dir(mooncake) if not x.startswith('_')][:20])
    try:
        print("has engine:", hasattr(mooncake, 'engine'))
        if hasattr(mooncake, 'engine'):
            print("engine.__file__:", getattr(mooncake.engine, "__file__", None))
            print("engine.TransferEngine:", mooncake.engine.TransferEngine)
    except Exception as e:
        print("engine access err:", type(e).__name__, e)
    try:
        print("has store:", hasattr(mooncake, 'store'))
    except Exception as e:
        print("store access err:", type(e).__name__, e)
except ImportError as e:
    print("IMPORT mooncake FAILED:", e)
except Exception as e:
    print("IMPORT mooncake ERROR:", type(e).__name__, e)
PYEOF

echo "===== 4. engine.so / libTransferEngine.so 在既有路径 ====="
find / -name "*.so*" \( -iname "*mooncake*" -o -iname "*transfer*engine*" -o -iname "engine*.so" \) 2>/dev/null | grep -v proc | head -30

echo "===== 5. pip 列表 mooncake 相关 ====="
pip list 2>/dev/null | grep -iE "moon|kvcache" | head

echo "===== 6. mooncake_src 源码树是否在场 ====="
ls -d /mock_910b/mooncake_src 2>/dev/null && echo "mooncake_src present"
ls /mock_910b/mooncake_src/ 2>/dev/null | head

echo "===== DONE ====="
