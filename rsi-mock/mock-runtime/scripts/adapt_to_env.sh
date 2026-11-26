#!/bin/bash
# 自适应对齐当前容器的 vllm / vllm-ascend / CANN 环境并重建全部假 .so + 自检能力。
# 用法（容器内）：bash /workspace/rsi-mock/mock-runtime/scripts/adapt_to_env.sh
set -euo pipefail

MOCK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARDENING_ROOT="$(cd "${MOCK_ROOT}/../mock-hardening" 2>/dev/null && pwd || true)"

echo "=== [1/4] 自动探测 vllm / vllm-ascend / CANN 路径 ==="
VLLM_SRC="${MOCK_VLLM_SRC:-}"
if [ -z "${VLLM_SRC}" ]; then
    if [ -d "/vllm-workspace/vllm" ]; then
        VLLM_SRC="/vllm-workspace/vllm"
    else
        VLLM_SRC="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).resolve().parent.parent)' 2>/dev/null || true)"
    fi
fi

VLLM_ASCEND_SRC="${MOCK_VLLM_ASCEND_SRC:-}"
if [ -z "${VLLM_ASCEND_SRC}" ]; then
    if [ -d "/vllm-workspace/vllm-ascend" ]; then
        VLLM_ASCEND_SRC="/vllm-workspace/vllm-ascend"
    else
        VLLM_ASCEND_SRC="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import vllm_ascend, pathlib; print(pathlib.Path(vllm_ascend.__file__).resolve().parent.parent)' 2>/dev/null || true)"
    fi
fi

MOCK_CANN="${MOCK_CANN:-}"
if [ -z "${MOCK_CANN}" ] || [ ! -f "${MOCK_CANN}/include/acl/acl.h" ]; then
    _ACL_H="$(find /usr/local/Ascend -name acl.h 2>/dev/null | sort -r | head -n 1 || true)"
    if [ -n "${_ACL_H}" ]; then
        MOCK_CANN="$(dirname "$(dirname "$(dirname "${_ACL_H}")")")"
    fi
fi

echo "  MOCK_ROOT       = ${MOCK_ROOT}"
echo "  VLLM_SRC        = ${VLLM_SRC:-<not found>}"
echo "  VLLM_ASCEND_SRC = ${VLLM_ASCEND_SRC:-<not found>}"
echo "  MOCK_CANN       = ${MOCK_CANN:-<not found>}"

if [ -n "${VLLM_SRC}" ] && [ -d "${VLLM_SRC}" ]; then
    ln -sfn "${VLLM_SRC}" "${MOCK_ROOT}/vllm_src"
fi
if [ -n "${VLLM_ASCEND_SRC}" ] && [ -d "${VLLM_ASCEND_SRC}" ]; then
    ln -sfn "${VLLM_ASCEND_SRC}" "${MOCK_ROOT}/vllm_ascend_src"
fi

echo "=== [2/4] 按当前源码自适应重建 12 个假 .so ==="
export MOCK_VLLM_ASCEND_SRC="${VLLM_ASCEND_SRC}"
export MOCK_CANN="${MOCK_CANN}"
for d in fake_libacl_rt fake_libascendcl fake_libascend_hal fake_libopapi \
         fake_libtorch_npu mock_hcom/fake_libhccl vllm_ascend_C_meta \
         fake_cann_toolkit; do
    echo "  -> building ${d}"
    ( cd "${MOCK_ROOT}/mock_packages/${d}" && bash build.sh ) || echo "  [WARN] ${d} build exited non-zero (continuing)"
done

echo "=== [3/4] 校验假 .so 产物与八类硬件能力 ==="
find "${MOCK_ROOT}/mock_packages" -name "*.so" | sort
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -S -c "
import sys, site, runpy
sys.path.insert(0, '${MOCK_ROOT}/mock_packages')
for sp in site.getsitepackages():
    if sp not in sys.path:
        sys.path.append(sp)
runpy.run_module('mock_backends.verify', run_name='__main__')
"

echo "=== [4/4] 校验 hardening SPI 观测点 ==="
if [ -n "${HARDENING_ROOT}" ] && [ -d "${HARDENING_ROOT}" ]; then
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_ASCEND_ARCH=Ascend910B3 python3 -S -c "
import sys, site
sys.path.insert(0, '${MOCK_ROOT}/mock_packages')
sys.path.insert(1, '${HARDENING_ROOT}')
if '${VLLM_SRC}': sys.path.insert(2, '${VLLM_SRC}')
if '${VLLM_ASCEND_SRC}': sys.path.insert(3, '${VLLM_ASCEND_SRC}')
for sp in site.getsitepackages():
    if sp not in sys.path:
        sys.path.append(sp)
from mock_bootstrap import bootstrap
bootstrap.install()
from hardening import attach, install, spi
attach.attach_mock()
install()
print(spi.describe())
"
fi
echo "=== ADAPTIVE SYNC COMPLETE ==="
