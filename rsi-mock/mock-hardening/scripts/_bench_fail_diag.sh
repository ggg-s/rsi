#!/bin/bash
set +e
echo "=== bench_serve.log 前 45 行（失败原因）==="
head -45 /mock_910b/_bench_results/bench_serve.log
echo ""
echo "=== bench_serve.log 中 error/Exception/Warning ==="
grep -nE "Error|error|Exception|404|400|Failed|denied|reject" /mock_910b/_bench_results/bench_serve.log | head -25
echo ""
echo "=== p0.log 错误上下文 ==="
grep -nE "Traceback|RuntimeError|ValidationError|out of memory|Error|400|404" /mock_910b/_bench_results/multi/p0.log | head -20
echo ""
echo "=== d0.log 错误上下文 ==="
grep -nE "Traceback|RuntimeError|ValidationError|out of memory|Error|400|404" /mock_910b/_bench_results/multi/d0.log | head -20
echo ""
echo "=== proxy.log 请求记录 ==="
grep -E "POST /v1/completions" /mock_910b/_bench_results/multi/proxy.log | tail -8
