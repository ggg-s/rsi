#!/bin/bash
set +e
cd /mock_910b
echo "=== files exist? ==="
ls -la scripts/start_multi_pd.sh scripts/start_common.sh scripts/start_prefiller.sh scripts/start_decoder.sh 2>&1
ls -la mock_packages/ 2>&1 | head -5
echo "=== 直接前台起，30s 后看日志 ==="
MOCK_MULTI_LOG_DIR=/tmp/mock_multi_dbg timeout 30 bash scripts/start_multi_pd.sh --n-p 1 --n-d 1 > /tmp/multi_dbg_keeper.log 2>&1
echo "keeper rc=$?"
echo "--- keeper tail ---"
tail -15 /tmp/multi_dbg_keeper.log
echo "--- dbg logs ---"
ls -la /tmp/mock_multi_dbg/ 2>&1
for f in /tmp/mock_multi_dbg/p0.log /tmp/mock_multi_dbg/d0.log /tmp/mock_multi_dbg/proxy.log; do
  echo "=== $f ==="; tail -12 "$f" 2>&1
done
echo "=== python3 / mock env ==="
which python3; python3 -V
echo "=== port check ==="
ss -tlnp 2>/dev/null | grep -E "19300|19350|19220" || echo "(ports free)"
