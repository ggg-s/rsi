#!/usr/bin/env python3
# 批次1 容器冒烟：engine/store import + store setup P2P 探测 + engine 双引擎内容回归
import ctypes, sys, traceback

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + " " + detail)

print("== 1. import (独立产物, 无 CANN) ==")
try:
    import mooncake.engine as eng
    check("import engine", True, getattr(eng, "__file__", "?"))
except Exception as e:
    check("import engine", False, repr(e)); traceback.print_exc()

try:
    import mooncake.store as st
    check("import store", True, getattr(st, "__file__", "?"))
    print("store attrs sample:", [a for a in dir(st) if not a.startswith("_")][:8])
except Exception as e:
    check("import store", False, repr(e)); traceback.print_exc()

print("== 2. store setup P2P 探测 ==")
try:
    from mooncake.store import MooncakeDistributedStore
    s = MooncakeDistributedStore()
    ret = s.setup({"local_hostname": "127.0.0.1", "metadata_server": "P2PHANDSHAKE"})
    print("STORE setup(P2P, config dict) ret =", ret, "(0=成功 负数=错误码)")
    if ret == 0:
        check("store setup P2P", True)
        try:
            print("health_check:", s.health_check())
        except Exception as e:
            print("health_check EXC:", type(e).__name__, e)
    else:
        check("store setup P2P", False, "ret=%s" % ret)
except Exception as e:
    check("store setup P2P", False, repr(e)); traceback.print_exc()

print("== 3. engine 双引擎 TCP 内容回归 ==")
try:
    from mooncake.engine import TransferEngine
    e1 = TransferEngine()
    r1 = e1.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    p1 = e1.get_rpc_port()
    e2 = TransferEngine()
    r2 = e2.initialize("127.0.0.2", "P2PHANDSHAKE", "tcp", "127.0.0.1")
    p2 = e2.get_rpc_port()
    print("ENGINE init:", r1, p1, r2, p2)
    s1 = ctypes.create_string_buffer(4096)
    d2 = ctypes.create_string_buffer(4096)
    ctypes.memset(s1, 0xC3, 4096)
    e1.register_memory(ctypes.addressof(s1), 4096)
    e2.register_memory(ctypes.addressof(d2), 4096)
    rw = e1.batch_transfer_sync_write("127.0.0.2:%d" % p2,
                                      [ctypes.addressof(s1)], [ctypes.addressof(d2)], [4096])
    got = bytes(d2.raw[:16])
    check("dual-engine write content", rw == 0 and got == b"\xc3" * 16, "ret=%s head=%s" % (rw, got.hex()))
except Exception as e:
    check("dual-engine", False, repr(e)); traceback.print_exc()
print("== DONE ==")
