#!/bin/bash
python3 -c 'import coverage; print("COV", coverage.__version__)'
echo "--- sitecustomize cov 挂钩 ---"
grep -nE 'COVERAGE_PROCESS|coverage' /mock_910b/sitecustomize.py 2>/dev/null
echo "--- coveragerc ---"
ls -la /mock_910b/.coveragerc 2>/dev/null
echo "--- 历史 COV_ROOT ---"
ls -d /tmp/v0*_cov /mock_910b/*cov* 2>/dev/null
echo "--- tb 目录 ---"
ls /mock_910b/tb 2>/dev/null | head
