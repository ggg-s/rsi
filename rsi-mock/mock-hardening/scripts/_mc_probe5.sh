#!/bin/bash
# 批次0 探测门-5：MC_FORCE_TCP=1 逃生阀 → initialize ret=0 + 双引擎内容校验
set +e
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.1.0/lib64/device/lib64:$LD_LIBRARY_PATH"
export MC_FORCE_TCP=1

echo "===== P1. MC_FORCE_TCP=1 + initialize(tcp) 单引擎 ====="
python3 - <<'PYEOF'
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    ret = e.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    print("initialize ret =", ret)
    if ret == 0:
        print("rpc_port =", e.get_rpc_port())
        import ctypes
        buf = ctypes.create_string_buffer(4096)
        addr = ctypes.addressof(buf)
        print("register_memory ret =", e.register_memory(addr, 4096))
        print("unregister_memory ret =", e.unregister_memory(addr))
    else:
        print("initialize FAILED")
except Exception as ex:
    import traceback
    print("P1 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "P1 rc=$?"

echo "===== P2. 双引擎 MC_FORCE_TCP 内容校验（e2 -> e1 write / e1 read）====="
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

    src = ctypes.create_string_buffer(4096)
    dst = ctypes.create_string_buffer(4096)
    ctypes.memset(src, 0xC3, 4096)
    a1 = ctypes.addressof(src); a2 = ctypes.addressof(dst)
    e1.register_memory(a1, 4096); e2.register_memory(a2, 4096)

    rw = e2.batch_transfer_sync_write("127.0.0.1:%d" % p1, [a1], [a2], [4096])
    print("e2->e1 write ret =", rw)
    got = bytes(dst.raw[:16])
    ok = got == b"\xc3"*16
    print("WRITE CONTENT_MATCH:", ok, "head:", got.hex())

    # reverse read: e1 reads e2's buffer into its own
    ctypes.memset(dst, 0, 4096)
    a1 = ctypes.addressof(src); a2 = ctypes.addressof(dst)
    rr = e1.batch_transfer_sync_write("127.0.0.2:%d" % p2, [a1], [a2], [4096])
    print("e1->e2 write(ret-read-eng) ret =", rr)
    got2 = bytes(dst.raw[:16])
    print("READ CONTENT_MATCH:", got2 == b"\xc3"*16, "head:", got2.hex())
except Exception as ex:
    import traceback
    print("P2 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "P2 rc=$?"
echo "===== DONE ====="
