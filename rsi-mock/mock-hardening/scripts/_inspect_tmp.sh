#!/bin/bash
set -u
T="/tmp/mock_e2e.kzFN2s"
echo "=== TMPDIR 文件 ==="
ls -la "$T" 2>&1 | head -30
echo "=== d.log 尾部 20 ==="
tail -20 "$T/d.log" 2>&1
echo "=== p.log 尾部 10 ==="
tail -10 "$T/p.log" 2>&1
echo "=== proxy.log 尾部 10 ==="
tail -10 "$T/proxy.log" 2>&1
echo "=== req/响应相关 ==="
ls -la "$T"/req* 2>&1
cat "$T"/req_body.json 2>&1 | head -5
echo "=== results.txt ==="
cat "$T"/results.txt 2>&1 | head -5
echo DONE
