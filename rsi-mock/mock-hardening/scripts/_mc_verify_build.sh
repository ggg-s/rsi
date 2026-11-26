#!/bin/bash
# 批次0 装配验收：独立 mooncake 产物 import + MC_FORCE_TCP initialize + 双引擎内容校验
set +e
export PYTHONPATH=/mock_910b/_mc_build/skb_install:$PYTHONPATH
export LD_LIBRARY_PATH=/mock_910b/_mc_build/skb_install/mooncake:$LD_LIBRARY_PATH
export MC_FORCE_TCP=1

echo "===== V1. 独立产物 import（不依赖 CANN）====="
cd /tmp
python3 - <<'PYEOF'
try:
    import mooncake.engine as eng
    print("IMPORT OK, file=", getattr(eng, "__file__", None))
except Exception as ex:
    print("IMPORT FAIL:", type(ex).__name__, ex)
    raise
PYEOF
echo "V1 rc=$?"

echo "===== V2. ldd 依赖面（应无 ascend）====="
ENG_SO=$(ls /mock_910b/_mc_build/skb_install/mooncake/engine*.so 2>/dev/null | head -1)
echo "engine so = $ENG_SO"
ldd $ENG_SO 2>/dev/null | grep -iE "ascend|hal|not found" | head

echo "===== V3. MC_FORCE_TCP=1 initialize(tcp) 单引擎 ====="
python3 - <<'PYEOF'
import ctypes
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    ret = e.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    print("initialize ret =", ret)
    if ret == 0:
        print("rpc_port =", e.get_rpc_port())
        buf = ctypes.create_string_buffer(4096)
        addr = ctypes.addressof(buf)
        print("register_memory ret =", e.register_memory(addr, 4096))
        print("unregister_memory ret =", e.unregister_memory(addr))
    else:
        print("initialize FAILED")
except Exception as ex:
    import traceback
    print("V3 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "V3 rc=$?"

echo "===== V4. 双引擎 TCP 内容校验（e2 -> e1 write / e1 -> e2 read）====="
python3 - <<'PYEOF'
import ctypes, os
try:
    from mooncake.engine import TransferEngine
    e1 = TransferEngine()
    r1 = e1.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    if r1 != 0: raise SystemExit("e1 init fail ret=%d" % r1)
    p1 = e1.get_rpc_port(); print("e1 port", p1)
    e2 = TransferEngine()
    r2 = e2.initialize("127.0.0.2", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    if r2 != 0: raise SystemExit("e2 init fail ret=%d" % r2)
    p2 = e2.get_rpc_port(); print("e2 port", p2)

    # 每引擎各备一个源(0xC3) + 一个收(空)；方向 = 发起方源buffer -> 接收方收buffer
    s1 = ctypes.create_string_buffer(4096)   # e1 源
    d1 = ctypes.create_string_buffer(4096)   # e1 收
    s2 = ctypes.create_string_buffer(4096)   # e2 源
    d2 = ctypes.create_string_buffer(4096)   # e2 收
    ctypes.memset(s1, 0xC3, 4096)
    ctypes.memset(s2, 0xC3, 4096)
    a_s1 = ctypes.addressof(s1); a_d1 = ctypes.addressof(d1)
    a_s2 = ctypes.addressof(s2); a_d2 = ctypes.addressof(d2)
    e1.register_memory(a_s1, 4096); e1.register_memory(a_d1, 4096)
    e2.register_memory(a_s2, 4096); e2.register_memory(a_d2, 4096)

    # e2 -> e1 write: e2 的 s2(0xC3) 搬到 e1 的 d1
    rw = e2.batch_transfer_sync_write("127.0.0.1:%d" % p1, [a_s2], [a_d1], [4096])
    print("e2->e1 write ret =", rw)
    got = bytes(d1.raw[:16])
    print("WRITE CONTENT_MATCH:", got == b"\xc3"*16, "head:", got.hex())

    # e1 -> e2 write(reverse): e1 的 s1(0xC3) 搬到 e2 的 d2
    rr = e1.batch_transfer_sync_write("127.0.0.2:%d" % p2, [a_s1], [a_d2], [4096])
    print("e1->e2 write(ret-read-eng) ret =", rr)
    got2 = bytes(d2.raw[:16])
    print("READ CONTENT_MATCH:", got2 == b"\xc3"*16, "head:", got2.hex())
except Exception as ex:
    import traceback
    print("V4 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "V4 rc=$?"
echo "===== DONE ====="
