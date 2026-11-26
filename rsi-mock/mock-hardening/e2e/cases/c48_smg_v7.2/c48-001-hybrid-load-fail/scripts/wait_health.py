#!/usr/bin/env python3
import sys
import time
import urllib.request

port = int(sys.argv[1])
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 1800.0
deadline = time.time() + timeout
while time.time() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            if r.status == 200:
                print("READY %d" % port)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print("TIMEOUT %d" % port)
sys.exit(1)
