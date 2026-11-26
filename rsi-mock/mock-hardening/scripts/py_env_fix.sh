#!/bin/bash
# 容器侧：向 mock 实际使用的 python3 装 pyarrow 并验证（脚本文件内引号不经过 ssh flatten）。
set -u
echo "== which =="; which python3
echo "== version =="; python3 -V
echo "== pip ver =="; python3 -m pip --version 2>&1 | head -1
echo "== before =="; python3 -c "import pyarrow; print('pyarrow', pyarrow.__version__)" 2>&1 | head -1
echo "== install =="; python3 -m pip install --quiet pyarrow 2>&1 | tail -4
echo "== after =="; python3 -c "import pyarrow; print('pyarrow', pyarrow.__version__)" 2>&1 | head -1
echo "DONE"
