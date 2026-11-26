#!/bin/bash
set +e
echo "=== p0.log 58-125（完整 traceback）==="
sed -n '58,125p' /mock_910b/_bench_results/multi/p0.log
