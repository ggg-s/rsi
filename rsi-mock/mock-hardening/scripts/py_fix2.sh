#!/bin/bash
# 容器侧：pyarrow 降级到 16.1.0（兼容 numpy 1.26，vllm torch 不动）+ 验证。
set -u
python3 -m pip install --quiet "pyarrow==16.1.0" 2>&1 | tail -3
python3 -c "import pyarrow, numpy; print('pyarrow', pyarrow.__version__, 'numpy', numpy.__version__, 'OK')" 2>&1 | tail -2
echo "DONE"
