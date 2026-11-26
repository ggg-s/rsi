#!/usr/bin/env python3
# 批次1 master 冒烟 v2：真 master + http metadata server -> store.setup -> put/get 内容往返
# metadata_server 走 HTTPStoragePlugin(USE_HTTP)，master_server_addr 走 master RPC
import ctypes, subprocess, time, sys, os

SKB = "/mock_910b/_mc_build/skb_install"
sys.path.insert(0, SKB)

MASTER = SKB + "/mooncake/mooncake_master"
META_SRV = SKB + "/mooncake/http_metadata_server.py"
PART_SEG = 16 * 1024 * 1024
META_PORT = 18080
MASTER_ADDR = "127.0.0.1:50051"

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + " " + detail)

procs = []

def spawn(args, log):
    f = open(log, "w")
    p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, text=True)
    procs.append(p)
    return p

def wait_alive(p, secs):
    for _ in range(secs * 4):
        if p.poll() is not None:
            return False, p.poll()
        time.sleep(0.25)
    return True, None

print("== 0. aiohttp 依赖 ==")
try:
    import aiohttp  # noqa: F401
    check("aiohttp deps", True, aiohttp.__file__)
except Exception as e:
    check("aiohttp deps", False, repr(e)); sys.exit(1)

print("== 1. 起 http metadata server (port %d) ==" % META_PORT)
try:
    mp = spawn([sys.executable, META_SRV, "--port", str(META_PORT)], "/tmp/meta_srv.log")
    alive, rc = wait_alive(mp, 5)
    check("meta server alive", alive, "rc=%s" % rc)
    if not alive:
        print("meta log:"); print(open("/tmp/meta_srv.log").read()[-3000:]); sys.exit(1)
except Exception as e:
    check("meta server start", False, repr(e)); sys.exit(1)

print("== 2. 起 master ==")
try:
    proc = spawn([MASTER, "--metrics_port=19003"], "/tmp/master.log")
    alive, rc = wait_alive(proc, 8)
    check("master alive", alive, "rc=%s" % rc)
    if not alive:
        print("master log:"); print(open("/tmp/master.log").read()[-3000:]); sys.exit(1)
except Exception as e:
    check("master start", False, repr(e)); sys.exit(1)

try:
    print("== 3. store setup (http metadata + master RPC) ==")
    from mooncake.store import MooncakeDistributedStore
    s = MooncakeDistributedStore()
    cfg = {
        "local_hostname": "127.0.0.1",
        "metadata_server": "http://127.0.0.1:%d/metadata" % META_PORT,
        "global_segment_size": str(PART_SEG),
        "local_buffer_size": str(PART_SEG),
        "protocol": "tcp",
        "master_server_addr": MASTER_ADDR,
    }
    ret = s.setup(cfg)
    print("STORE setup ret =", ret, "(0=成功 负数=错误码)")
    if ret != 0:
        check("store setup", False, "ret=%s" % ret)
        sys.exit(1)
    check("store setup", True)

    print("== 4. put/get 内容往返 ==")
    key = "k_hello"
    payload = b"mooncake-l1-store-content-check-" * 64
    pk = s.put(key, payload)
    print("put ret =", pk)
    okk = s.is_exist(key)
    print("is_exist =", okk)
    got = s.get(key)
    print("get len =", len(got))
    check("put/get content", got == payload, "len=%d match=%s" % (len(got), got[:24]))
    rm = s.remove(key, True)
    print("remove force ret =", rm)
    check("remove", s.is_exist(key) == 0, "is_exist after=%s" % s.is_exist(key))
    hc = s.health_check()
    print("health_check =", hc)
    check("health_check", hc == 0, "rc=%s" % hc)
    print("store attrs:", [a for a in dir(s) if not a.startswith("_")][:12])
except Exception as e:
    import traceback; traceback.print_exc()
    check("store flow", False, repr(e))
finally:
    for p in reversed(procs):
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=8)
            except Exception: p.kill()
    print("== DONE ==")
