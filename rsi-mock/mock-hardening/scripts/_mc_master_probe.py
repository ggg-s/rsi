#!/usr/bin/env python3
# master 退出深挖探针：stderr 分离 + 逐秒 poll + verbose + 退出后端口复测
import socket, subprocess, time

def try_bind(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port))
        return True, None
    except OSError as e:
        return False, e
    finally:
        s.close()

for port in (50051, 19003):
    ok, err = try_bind(port)
    print("pre-bind", port, "free=", ok, err)

MASTER = "/mock_910b/_mc_build/skb_install/mooncake/mooncake_master"
out = open("/tmp/m4.out.log", "w"); errf = open("/tmp/m4.err.log", "w")
p = subprocess.Popen(
    [MASTER, "--metrics_port=19003", "--v=1", "--alsologtostderr"],
    stdout=out, stderr=errf, text=True)
t0 = time.time()
last_poll = None
while time.time() - t0 < 6:
    now_poll = p.poll()
    if now_poll is not None and last_poll is None:
        print("EXITED rc=%d at %.2fs" % (now_poll, time.time() - t0))
    last_poll = now_poll
    time.sleep(0.3)
after_poll = p.poll()
print("final poll =", after_poll)
for port in (50051, 19003):
    ok, err = try_bind(port)
    print("after-bind", port, "free=", ok, err)
if p.poll() is None:
    p.terminate()
    try: p.wait(5)
    except Exception: p.kill()
out.close(); errf.close()
print("=== ERR log ===")
print(open("/tmp/m4.err.log").read()[-4000:])
print("=== OUT tail ===")
print(open("/tmp/m4.out.log").read()[-1500:])
print("DONE")
