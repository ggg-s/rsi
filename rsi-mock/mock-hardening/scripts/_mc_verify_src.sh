#!/bin/bash
# 批次0 核对：容器内 mooncake_src 是否 main 分支 + wheel 加载路径
set +e
echo "===== 1. 容器内源码 MC_FORCE_TCP 逃生阀 ====="
grep -n "MC_FORCE_TCP" /mock_910b/mooncake_src/mooncake-transfer-engine/src/transfer_engine_impl.cpp | head -8
echo "===== 2. 本地同文件 md5 vs 容器 ====="
md5sum /mock_910b/mooncake_src/mooncake-transfer-engine/src/transfer_engine_impl.cpp
echo "===== 3. mooncake engine/store 加载路径（-npu wheel）====="
python3 - <<'PYEOF'
try:
    import mooncake.engine as eng
    print("engine __file__:", getattr(eng, "__file__", None))
except Exception as ex:
    print("engine import err:", type(ex).__name__, ex)
try:
    import mooncake.store as st
    print("store __file__:", getattr(st, "__file__", None))
except Exception as ex:
    print("store import err:", type(ex).__name__, ex)
PYEOF
echo "===== 4. pip 显示 mooncake 相关包 ====="
pip3 list 2>/dev/null | grep -iE "moon|transfer-engine"
echo "===== DONE ====="
