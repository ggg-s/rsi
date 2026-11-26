#!/bin/bash
# 容器内自检：benchmark 入口 + 版本 + lib 目录
set +e
echo "=== .mock_src_version ==="
cat /mock_910b/.mock_src_version 2>/dev/null || echo "(no stamp)"
echo "=== benchmarks dir ==="
ls -la /mock_910b/vllm_src/vllm/benchmarks/ 2>/dev/null || echo "(no benchmarks dir)"
echo "=== serve.py __main__ / main ==="
grep -n "__main__\|def main\|argparse\|parse_args" /mock_910b/vllm_src/vllm/benchmarks/serve.py 2>/dev/null | head -20 || echo "(no serve.py)"
echo "=== vllm __main__ / CLI bench ==="
grep -rn "bench" /mock_910b/vllm_src/vllm/__main__.py 2>/dev/null | head
which vllm 2>/dev/null
vllm --help 2>&1 | head -30
echo "=== python -m serve --help RC test ==="
cd /mock_910b
MOCK_AUTOLOAD=1 timeout 120 python3 -m vllm.benchmarks.serve --help >/tmp/bshelp2.out 2>/tmp/bshelp2.err
echo "RC=$?"
echo "--- stdout ---"; head -30 /tmp/bshelp2.out
echo "--- stderr ---"; head -20 /tmp/bshelp2.err
