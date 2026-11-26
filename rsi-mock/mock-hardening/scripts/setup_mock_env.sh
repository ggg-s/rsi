#!/bin/bash
# setup_mock_env.sh -- 910B mock 环境准备（A2 / K1）
#
# 两种用法：
#   1) 宿主机（199）：创建 mock 容器（不动任何现有容器）
#        bash scripts/setup_mock_env.sh --create-container
#   2) 容器内：安装 torch + vllm/vllm-ascend（editable）+ 编译假 .so
#        bash /mock_910b/scripts/setup_mock_env.sh --in-container
#
# 硬条件（doc 41 §1.1）：不挂 /dev/davinci*、不装 CANN、不真调 NPU、不动现有容器、
# 不在 199 宿主机 apt/pip install（只在容器内装）。
set -euo pipefail

# ---- 可覆盖配置 ----
CONTAINER_NAME="${MOCK_CONTAINER_NAME:-mock-dsv4-mvp}"
MOCK_ROOT="${MOCK_ROOT:-/mock_910b}"
HOST_MOCK_DIR="${HOST_MOCK_DIR:-/home/mock_910b}"
IMAGE="${MOCK_IMAGE:-arm64v8/ubuntu:22.04}"
PIP_INDEX="${MOCK_PIP_INDEX:-https://mirrors.sangfor.org/pypi/simple}"

log() { printf '[setup_mock_env] %s\n' "$*"; }
die() { printf '[setup_mock_env] ERROR: %s\n' "$*" >&2; exit 1; }

create_container() {
    log "检查是否已有同名容器: ${CONTAINER_NAME}"
    if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        die "容器 ${CONTAINER_NAME} 已存在；如确认可删请手动 'docker rm -f ${CONTAINER_NAME}' 后重试（本脚本不自动删）"
    fi

    log "记录现有容器（用于事后确认生产不受影响）"
    docker ps --format '{{.Names}}\t{{.Status}}' | tee /tmp/mock_containers_before.txt

    log "创建 mock 容器（不挂 davinci / 不装 CANN）"
    docker run -d --name "${CONTAINER_NAME}" \
        --network host \
        --cpus "${MOCK_CPUS:-16}" --memory "${MOCK_MEMORY:-200g}" \
        -v /mnt/sfs_turbo:/mnt/sfs_turbo:ro \
        -v "${HOST_MOCK_DIR}:${MOCK_ROOT}" \
        -e PYTHONPATH="${MOCK_ROOT}/mock_packages" \
        -e MOCK_NPU_MEM_GB="${MOCK_NPU_MEM_GB:-64}" \
        -e MOCK_HOST_ID="${MOCK_HOST_ID:-mock-199}" \
        "${IMAGE}" sleep infinity

    log "创建完成。当前容器："
    docker ps --format '{{.Names}}\t{{.Status}}'
    log "★请对照 /tmp/mock_containers_before.txt 确认生产容器（dsv41-poc / bench_test）仍在跑"
}

in_container() {
    log "容器内环境准备（MOCK_ROOT=${MOCK_ROOT}）"

    log "安全自检：无 davinci / 无 CANN"
    ls /dev/davinci* 2>/dev/null && die "存在 /dev/davinci*，违反 mock 硬条件" || log "OK: 无 davinci"
    ls /usr/local/Ascend 2>/dev/null && die "存在 /usr/local/Ascend，违反 mock 硬条件" || log "OK: 无 CANN"

    # ★必需：vllm-ascend 的 setup.py gen_build_info() 读 envs.SOC_VERSION 生成
    #   _build_info.py（__device_type__）；未设则回退 npu-smi 探测 → mock 无真卡必失败
    #   → pip install -e 直接 RuntimeError。必须显式设为 A2 对应值。
    #   （A2 ↔ get_soc_version()=220，与 check_ascend_device_type() 的 assert 一致）
    export SOC_VERSION="${SOC_VERSION:-ascend910b1}"
    log "SOC_VERSION=${SOC_VERSION}（→ _build_info.__device_type__='A2'）"

    log "安装基础工具"
    apt-get update -qq && apt-get install -y -qq python3 python3-pip gcc make

    log "安装 torch（CPU 版，内部源）"
    pip install --break-system-packages -i "${PIP_INDEX}" torch

    log "安装 vllm / vllm-ascend（editable，源码来自挂载目录）"
    [ -d "${MOCK_ROOT}/vllm_src" ]        || die "缺少 ${MOCK_ROOT}/vllm_src"
    [ -d "${MOCK_ROOT}/vllm_ascend_src" ] || die "缺少 ${MOCK_ROOT}/vllm_ascend_src"
    pip install --break-system-packages -e "${MOCK_ROOT}/vllm_src"
    SOC_VERSION="${SOC_VERSION}" pip install --break-system-packages -e "${MOCK_ROOT}/vllm_ascend_src"

    log "编译假 .so"
    bash "${MOCK_ROOT}/scripts/build_fake_sos.sh"

    log "环境自检"
    python3 -c "import torch; print('torch', torch.__version__)"
    python3 -c "from vllm_ascend import _build_info; print('_build_info.__device_type__ =', getattr(_build_info,'__device_type__','<缺失>'))"
    log "完成。进入阶段 1 前请确认 mock_packages 各包占位可 import"
}

build_fake_sos() {
    log "编译全部假 .so"
    for d in fake_libascendcl fake_libacl_rt; do
        if [ -f "${MOCK_ROOT}/mock_packages/${d}/build.sh" ]; then
            log "  -> ${d}"
            bash "${MOCK_ROOT}/mock_packages/${d}/build.sh"
        else
            log "  -- ${d} 暂无 build.sh（未实装，跳过）"
        fi
    done
    export LD_LIBRARY_PATH="${MOCK_ROOT}/mock_packages/fake_libascendcl:${LD_LIBRARY_PATH:-}"
    log "遮蔽已就绪: LD_LIBRARY_PATH 首位 = fake_libascendcl"
}

case "${1:---help}" in
    --create-container) create_container ;;
    --in-container)     in_container ;;
    --build-sos)        build_fake_sos ;;
    --help|*)
        cat <<EOF
用法: bash $0 [--create-container | --in-container | --build-sos]

  --create-container  宿主机（199）创建 mock 容器（不动现有容器）
  --in-container      容器内准备环境（装 torch/vllm + 编译假 .so）
  --build-sos         仅编译假 .so

环境变量: MOCK_CONTAINER_NAME / MOCK_ROOT / HOST_MOCK_DIR / MOCK_IMAGE / MOCK_CPUS / MOCK_MEMORY / PIP_INDEX
EOF
        ;;
esac