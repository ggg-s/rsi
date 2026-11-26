#!/bin/bash
set +e
for f in p0.log d0.log proxy.log; do
  echo "=== ${f} 错误关键词命中 ==="
  grep -nE 'Traceback|RuntimeError|ValidationError|out of memory|OOM Killed' \
    /mock_910b/_bench_results/multi/${f} 2>/dev/null | head -6
done
echo "=== 若为 traceback，看上下文 ==="
grep -n -A4 "Traceback" /mock_910b/_bench_results/multi/p0.log /mock_910b/_bench_results/multi/d0.log 2>/dev/null | head -30
