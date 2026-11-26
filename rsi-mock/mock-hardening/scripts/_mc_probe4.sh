#!/bin/bash
# 批次0 探测门-4：protocol=tcp / "" 绕开 AscendDirectTransport 后 initialize 能否 ret=0 + 双引擎传输
set +e
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.1.0/lib64/device/lib64:$LD_LIBRARY_PATH"

echo "===== P1. initialize(protocol='tcp') 单引擎 ====="
python3 - <<'PYEOF'
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    ret = e.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    print("initialize(tcp) ret =", ret)
    if ret == 0:
        print("rpc_port =", e.get_rpc_port())
        import ctypes
        buf = ctypes.create_string_buffer(4096)
        addr = ctypes.addressof(buf)
        r = e.register_memory(addr, 4096)
        print("register_memory ret =", r)
        if r != 0:
            print("register FAILED")
        r = e.unregister_memory(addr)
        print("unregister_memory ret =", r)
    else:
        print("initialize(tcp) FAILED")
except Exception as ex:
    import traceback
    print("P1 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "P1 rc=$?"

echo "===== P2. initialize(protocol='') 单引擎 ====="
python3 - <<'PYEOF'
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    ret = e.initialize("127.0.0.1", "P2PHANDSHAKE", "", "127.0.0.1")
    print("initialize('') ret =", ret)
    if ret == 0:
        print("rpc_port =", e.get_rpc_port())
except Exception as ex:
    import traceback
    print("P2 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "P2 rc=$?"

echo "===== P3. 双引擎 tcp 互传（同进程）内容校验 ====="
python3 - <<'PYEOF'
try:
    from mooncake.engine import TransferEngine
    import ctypes
    e1 = TransferEngine()
    r1 = e1.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    print("e1 init ret", r1)
    if r1 != 0: raise SystemExit("e1 init fail")
    p1 = e1.get_rpc_port(); print("e1 rpc port", p1)

    e2 = TransferEngine()
    r2 = e2.initialize("127.0.0.2", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    print("e2 init ret", r2)
    if r2 != 0: raise SystemExit("e2 init fail")
    p2 = e2.get_rpc_port(); print("e2 rpc port", p2)

    src = ctypes.create_string_buffer(4096)
    dst = ctypes.create_string_buffer(4096)
    ctypes.memset(src, 0xAB, 4096)
    a1 = ctypes.addressof(src); a2 = ctypes.addressof(dst)
    e1.register_memory(a1, 4096); e2.register_memory(a2, 4096)

    # e2 -> e1 : batch_transfer_sync_write(src=e2, dst=e1)
    wt = ("127.0.0.1:%d" % p1)
    rw = e2.batch_transfer_sync_write(wt, [a1], [a2], [4096])
    print("e2->e1 batch_transfer_sync_write ret =", rw)
    got = bytes(dst.raw[:16])
    print("dst head:", got.hex(), "expect ab"*16)
    ok = got == b"\xab"*16
    print("CONTENT_MATCH:", ok)
except Exception as ex:
    import traceback
    print("P3 EXC:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF
echo "P3 rc=$?"
echo "===== DONE ====="
