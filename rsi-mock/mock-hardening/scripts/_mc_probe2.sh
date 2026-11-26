#!/bin/bash
# 批次0 探测门-2：import mooncake.engine/store（无 mock_bootstrap 遮蔽）崩不崩 + ldd + 最小 initialize
set +e
echo "===== A. import mooncake.engine（干净解释器，无遮蔽）====="
python3 - <<'PYEOF'
try:
    import mooncake.engine as eng
    print("IMPORT mooncake.engine OK, __file__=", getattr(eng, "__file__", None))
    print("TransferEngine:", getattr(eng, "TransferEngine", None))
    print("SUPPORT attrs:", {a: getattr(eng, a) for a in dir(eng) if a.startswith("SUPPORT_")})
except Exception as e:
    import traceback
    print("IMPORT mooncake.engine FAILED:", type(e).__name__, e)
    traceback.print_exc()
PYEOF

echo "===== B. import mooncake.store ====="
python3 - <<'PYEOF'
try:
    import mooncake.store as st
    print("IMPORT mooncake.store OK, __file__=", getattr(st, "__file__", None))
    print("store symbols:", [x for x in dir(st) if not x.startswith('_')][:30])
except Exception as e:
    import traceback
    print("IMPORT mooncake.store FAILED:", type(e).__name__, e)
    traceback.print_exc()
PYEOF

echo "===== C. ldd mooncake/engine.so（完整依赖面）====="
SO=$(python3 -c "import mooncake, os; p=os.path.dirname(mooncake.__file__); print(os.path.join(p,'engine.so'))" 2>/dev/null)
echo "engine.so = $SO"
ldd "$SO" 2>&1 | head -40

echo "===== D. 最小 initialize（P2PHANDSHAKE/ascend，host 内存）====="
python3 - <<'PYEOF'
import os
try:
    from mooncake.engine import TransferEngine
    print("TransferEngine class:", TransferEngine)
    e = TransferEngine()
    host = "127.0.0.1"
    # initialize(local_hostname, conn_string, protocol, device_name)
    ret = e.initialize(host, "P2PHANDSHAKE", "ascend", host)
    print("initialize ret =", ret)
    if ret == 0:
        port = e.get_rpc_port()
        print("rpc_port =", port)
        import ctypes
        buf = ctypes.create_string_buffer(4096)
        addr = ctypes.addressof(buf)
        r2 = e.register_memory(addr, 4096)
        print("register_memory ret =", r2)
        r3 = e.unregister_memory(addr)
        print("unregister_memory ret =", r3)
    else:
        print("initialize failed, engine unusable")
except Exception as ex:
    import traceback
    print("MIN INIT FAILED:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF

echo "===== DONE ====="
