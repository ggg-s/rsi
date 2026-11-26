#!/bin/bash
set +e
echo "=== 19220 端口状态 ==="
ss -tlnp 2>/dev/null | grep -E "19220|19300|19350" || echo "(none listening)"
echo "=== curl 探测 ==="
timeout 5 curl -sf -o /dev/null -w "health %{http_code}\n" http://127.0.0.1:19220/healthcheck 2>&1
timeout 5 curl -sf -o /dev/null -w "models %{http_code}\n" http://127.0.0.1:19220/v1/models 2>&1
echo "=== 相关进程 ==="
ps -eo pid,ppid,stat,cmd | grep -E "proxy_server|load_balance|start_multi|498901" | grep -v grep | head
echo "=== 现有 multi 日志 ==="
ls -la /mock_910b/_bench_results/multi/ 2>/dev/null | head -20
echo "=== proxy.log tail ==="
tail -15 /mock_910b/_bench_results/multi/proxy.log 2>/dev/null
