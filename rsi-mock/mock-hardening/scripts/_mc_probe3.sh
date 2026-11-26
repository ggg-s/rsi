#!/bin/bash
# 批次0 探测门-3：真 hal 路径补路 → import mooncake.engine/store + 最小 initialize
set +e
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.1.0/lib64/device/lib64:$LD_LIBRARY_PATH"
echo "try REAL hal path: /usr/local/Ascend/cann-9.1.0/lib64/device/lib64 (libascend_hal.so)"
ls -la /usr/local/Ascend/cann-9.1.0/lib64/device/lib64/libascend_hal.so 2>&1

echo "===== A. import mooncake.engine + 方法面 ====="
python3 - <<'PYEOF'
try:
    import mooncake.engine as eng
    print("IMPORT OK, __file__=", getattr(eng,"__file__",None))
    TE = eng.TransferEngine
    print("TransferEngine:", TE)
    methods = [m for m in dir(TE) if not m.startswith('_')]
    print("methods:", methods)
except Exception as e:
    import traceback
    print("IMPORT FAILED:", type(e).__name__, e)
    traceback.print_exc()
PYEOF

echo "===== B. import mooncake.store + 方法面 ====="
python3 - <<'PYEOF'
try:
    import mooncake.store as st
    print("IMPORT OK, __file__=", getattr(st,"__file__",None))
    print("store symbols:", [x for x in dir(st) if not x.startswith('_')][:40])
except Exception as e:
    import traceback
    print("IMPORT FAILED:", type(e).__name__, e)
    traceback.print_exc()
PYEOF

echo "===== C. 最小 initialize + register/transfer ====="
python3 - <<'PYEOF'
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    ret = e.initialize("127.0.0.1", "P2PHANDSHAKE", "ascend", "127.0.0.1")
    print("initialize ret =", ret)
    if ret == 0:
        print("rpc_port =", e.get_rpc_port())
        import ctypes, os
        buf = ctypes.create_string_buffer(4096)
        addr = ctypes.addressof(buf)
        print("register_memory ret =", e.register_memory(addr, 4096))
        # second engine for transfer
        e2 = TransferEngine()
        ret2 = e2.initialize("127.0.0.1:1", "P2PHANDSHAKE", "ascend", "127.0.0.1")
        print("e2 initialize ret =", ret2)
        if ret2 == 0:
            buf2 = ctypes.create_string_buffer(4096)
            addr2 = ctypes.addressof(buf2)
            e2.register_memory(addr2, 4096)
            peer_port = e.get_rpc_port()
            print("try batch_transfer_sync_write e1->e2 target=rpc_port", peer_port)
            # write from e2 to e1
            r = e2.batch_transfer_sync_write("127.0.0.1:"+str(peer_port),[buf2],[addr],[4096])
            print("batch_transfer_sync_write ret =", r)
    else:
        print("initialize failed")
except Exception as ex:
    import traceback
    print("MIN INIT FAILED:", type(ex).__name__, ex)
    traceback.print_exc()
PYEOF

echo "===== DONE ====="
