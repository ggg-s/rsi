#!/bin/bash
# 探测容器 coverage 自动接线（a1_coverage.pth / process_startup）与版本（2026-10-22 B2 回灌前置）
set -u
echo "=== site-packages *.pth ==="
python3 - <<'PY'
import site, glob
for sp in site.getsitepackages():
    for p in glob.glob(sp + '/*.pth'):
        print(p)
        try:
            print('   ->', open(p).read().strip().replace('\n', ' | '))
        except Exception as e:
            print('   (read err)', e)
PY
echo "=== coverage version ==="
python3 -c "import coverage; print(coverage.__version__)"
echo "=== process_startup 接线探测 ==="
rm -rf /tmp/cov_probe
mkdir -p /tmp/cov_probe
export COVERAGE_PROCESS_START=/mock_910b/.coveragerc_v023
export COVERAGE_FILE=/tmp/cov_probe/.coverage
python3 -c "print('probe-child-ran')"
echo "data files: $(ls -1 /tmp/cov_probe/.coverage.* 2>/dev/null | wc -l)"
ls -la /tmp/cov_probe/ 2>/dev/null
PYCHECK=$?
echo "=== coveragerc md5（容器）==="
md5sum /mock_910b/.coveragerc_v023
echo "PROBE_DONE rc=${PYCHECK}"
