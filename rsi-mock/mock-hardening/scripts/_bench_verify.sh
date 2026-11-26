#!/bin/bash
set +e
echo "=== 预清理 ==="
bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
rm -rf /mock_910b/_bench_results && mkdir -p /mock_910b/_bench_results
echo "=== 跑 bench（DSV4 regress 档，小压力：2 请求 IL=32 OL=8）==="
bash /mock_910b/_bench_run_one.sh \
  "MOCK_CPU_OFFLOAD_BYTES=206158430208" \
  "2,32,8,1,2,dsv4,/mock_910b/fake_weights/dsv4-w8a8" \
  /mock_910b/_bench_results
echo "=== bench_serve.log 尾部 ==="
tail -30 /mock_910b/_bench_results/bench_serve.log 2>/dev/null
