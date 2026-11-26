#!/bin/bash
set +e
echo "=== mock_kv shm 段数 ==="
ls /dev/shm/ 2>/dev/null | grep -c mock_kv || echo 0
echo "=== 主机内存 ==="
free -g | head -2
echo "=== 19300/19350/19220 端口 ==="
ss -tlnp 2>/dev/null | grep -E "19220|19300|19350" || echo "(free)"
echo "=== 残留 mock 进程 ==="
ps -eo pid,cmd | grep -E "start_multi_pd|vllm serve|proxy_server" | grep -v grep | head
