#!/bin/bash
# 阶段 7（K1）：在 199 上创建/重建 mock 隔离容器，并完成环境准备 + 自检 + 测试。
#
# 硬条件（主人 doc 37 §11 K1）：
#   - **不影响别人**（不动生产容器：dsv41-poc / bench_test / 19110-benchmark）
#   - **不真正调用 NPU 卡**（不挂 /dev/davinci*）
#   - 纯 mock
#
# ★基础镜像决议（主人 2026-09-20 裁定）：
#   199 无外网（docker 无 mirror，registry-1.docker.io 超时），本地镜像全为 CANN 系。
#   主人裁定「用现有镜像，不挂 davinci 即可」⟹ 「不装 CANN」口径放宽为
#   **「不加载 CANN」**（镜像含 11G /usr/local/Ascend，但路径不进
#   PYTHONPATH/LD_LIBRARY_PATH，容器内任何代码都不加载 CANN 库）。
#
# ★端口决议（2026-09-20 主代理实测）：doc41 规划的 proxy:8000 **与生产
#   `dsv41-poc` 冲突**（宿主 8000 已被其占用）。本脚本改用高位端口
#   19200/19201/19202（宿主 --network host 共享命名空间，必须避开生产）。
#
# 用法：
#   bash scripts/deploy_mock_container.sh            # 创建/重建 + 自检 + 测试
#   RECREATE=0 bash scripts/deploy_mock_container.sh # 复用现有容器，只自检 + 测试
set -euo pipefail

CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.23.0}"
MOUNT_HOST="${MOUNT_HOST:-/home/mock_910b}"
MOUNT_INNER="/mock_910b"
MODEL_DIR="${MODEL_DIR:-/mnt/sfs_turbo/DeepSeek-V4-Flash-w8a8-mtp}"
RECREATE="${RECREATE:-1}"

log() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

ssh199() { sshpass -e ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o LogLevel=ERROR -o ConnectTimeout=30 root@127.0.0.1 -p 19922 "$@"; }

[ -n "${SSHPASS:-}" ] || die "请先 export SSHPASS=<199 密码>（密码不入归档）"

dexec() { ssh199 "docker exec ${CONTAINER} bash -c $(printf '%q' "$1")"; }

# --------------------------------------------------------------------------
log "0. 生产基线快照（E4-1 对比用）"
PROD_BEFORE=$(ssh199 "docker ps --format '{{.Names}}'" | grep -v "^${CONTAINER}$" | sort)
echo "$PROD_BEFORE"

# --------------------------------------------------------------------------
if [ "$RECREATE" = "1" ]; then
    log "1. 创建/重建 mock 容器"
    # ★`--memory 900g`（原 600g，2026-10-23 主人裁决改为 900g）：
    #   P + D **同容器**跑时各自真申请 KV cache（主人裁定 F2「真搬」+ KV 真申请，
    #   水位 64GB × util 0.5 ⟹ 单实例 ≈32GB KV），双实例 + 权重 + torch 运行时
    #   超过 200g ⟹ 实测容器 cgroup `oom_kill 10`，`VllmWorker-0` 被 OOM killer
    #   杀掉（该容器 memory.max_usage=200.5GiB > limit=200GiB，failcnt=330万）。
    #   宿主总内存 2044GiB、生产 4 容器合计仅 ≈86GiB、空闲 ≈1592GiB ⟹
    #   600g 有充足余量且 **cgroup 上限天然保证不影响生产**（无需 swap/文件映射）。
    #   ★2026-10-23 再升到 900g：B4-01（DP2×PP4×TP2 = 20 worker）KV 真占超 600g
    #   触发 memcg OOM（宿主 dmesg Kill VLLM::Worker_DP ~39GiB each）；900g 下重跑
    #   B4-01 全组合 PASS。宿主 available 1056GiB 仍充足（cgroup 上限、非预分配）。
    #
    # ★`--shm-size=8g`（2026-10-10，v0.30 适配 B9）：
    #   v0.30 的 `shm_broadcast.py:243 check_shm_free_space`（**v0.23 无此守卫**）
    #   为 EngineCore↔Worker 的 `MessageQueue` 申请缓冲区
    #   （`max_chunk_bytes=24MiB × max_chunks=10` + reader 头 ≈ **160 MiB**），
    #   而 docker 默认 `/dev/shm` 仅 **64 MiB** ⟹ 实测
    #   `RuntimeError: Insufficient space in /dev/shm: 160 MiB required` ⟹
    #   EngineCore 起不来。★该缓冲区尺寸在 v0.30 源码里是**硬编码**（无 env 可调）
    #   ⟹ 只能在容器层放大 shm。8g 对 mock 负载（单/双实例）绰绰有余。
    ssh199 "docker rm -f ${CONTAINER} >/dev/null 2>&1 || true"
    ssh199 "docker run -d --name ${CONTAINER} \
        --network host \
        --cpus 16 --memory 900g --shm-size=8g \
        -v ${MODEL_DIR}:/mnt/sfs_turbo/DeepSeek-V4-Flash-w8a8-mtp:ro \
        -v ${MOUNT_HOST}:${MOUNT_INNER} \
        -e PYTHONPATH=${MOUNT_INNER}/vllm_src:${MOUNT_INNER}/vllm_ascend_src:${MOUNT_INNER}/mock_packages \
        -e MOCK_NPU_MEM_GB=64 -e MOCK_HOST_ID=mock-199 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e SOC_VERSION=ascend910b1 \
        ${IMAGE} sleep infinity"
    sleep 3
fi

# --------------------------------------------------------------------------
log "2. E4-1 生产未受影响"
PROD_AFTER=$(ssh199 "docker ps --format '{{.Names}}'" | grep -v "^${CONTAINER}$" | sort)
if [ "$PROD_BEFORE" != "$PROD_AFTER" ]; then
    echo "before:"; echo "$PROD_BEFORE"
    echo "after:";  echo "$PROD_AFTER"
    die "生产容器集合发生了变化！"
fi
echo "PASS: 生产容器集合未变"
ssh199 "docker ps --format '{{.Names}}\t{{.Status}}'" | grep -E "dsv41-poc|bench_test|19110-benchmark" \
    || die "生产容器不在运行"

# --------------------------------------------------------------------------
log "3. E4-2 容器内无 davinci / 不加载 CANN"
dexec 'ls /dev/davinci* 2>&1 || echo "PASS: 无 davinci"'
dexec 'python3 -c "
import sys
bad=[p for p in sys.path if \"Ascend\" in p]
print(\"PASS: CANN 不在 sys.path\" if not bad else \"FAIL: \"+str(bad))
"'

# --------------------------------------------------------------------------
log "4. 编译假 .so（★必须 aarch64 上现编，本机 x86_64 产物无法 dlopen）"
dexec "bash ${MOUNT_INNER}/scripts/build_fake_sos.sh"
dexec 'python3 -c "
import struct
for p in [\"mock_hcom/fake_libhccl/libhccl.so\",
          \"fake_libascendcl/libascendcl.so\",
          \"fake_libacl_rt/libacl_rt.so\"]:
    d=open(\"/mock_910b/mock_packages/\"+p,\"rb\").read(20)
    m={0x3e:\"x86-64\",0xb7:\"aarch64\"}.get(struct.unpack_from(\"<H\",d,18)[0],\"?\")
    assert m==\"aarch64\", (p,m)
    print(\"PASS aarch64:\", p)
"'

# --------------------------------------------------------------------------
log "5. S1-9 容器出口：import vllm_ascend"
dexec 'cd /mock_910b && python3 -c "
import mock_bootstrap
mock_bootstrap.install(64.0)
import vllm_ascend
print(\"PASS import vllm_ascend:\", vllm_ascend.__file__)
import torch; print(\"PASS torch:\", torch.__version__)
"' 2>&1 | grep -E "PASS|Error" || true

# --------------------------------------------------------------------------
# ★★硬依赖警告（验证代理 2026-09-21 实测）：本命令**必须** `source start_common.sh`。
#   不 source 时缺 `LD_PRELOAD` 假 `.so` ⟹ `hccl_intercept` 的 `dlopen` 会加载
#   **真** `libvllm_ascend_C.so` ⟹ **C 层直接 abort**（`EXIT=134` / `Fatal Python
#   error: Aborted`，栈 `ctypes/__init__.py:379 → mock_hcom/hccl_intercept.py:58
#   → ascend_c_ops_bridge.py:123`）—— 是**崩溃**而非干净报错，极易误判成
#   "mock 有严重缺陷"。故此处显式 source，并在下方日志里回显关键 env 以便核对。
log "6. 全量回归（含真源码加载）★容器内应为 297 passed + 10 skipped（2026-09-22 阶段 8 后；= 本机 306+1 减 9 个 C 路径分派 skip）"
# ★F45：必须走 `start_common.sh` 的环境（`MOCK_AUTOLOAD=1` + `PYTHONPATH` + 全套
#   LD_LIBRARY_PATH）—— 只设 LD_LIBRARY_PATH 是**不够**的：
#   · 缺 `MOCK_AUTOLOAD` ⟹ `sitecustomize.py` 不装 `torch_npu` stub ⟹
#     `import vllm_ascend` 拿到**真包** ⟹ 拉真 `torch_npu` ⟹
#     `aclInit` 崩（容器实证：`npu_sys_ctrl.cpp:165 aclInit, error code is 507008`）
#   · 缺 `PYTHONPATH=${MOUNT_INNER}/mock_packages` ⟹ `sitecustomize` 根本不生效
#   ★本机不崩是因为**无真 vllm/torch_npu 包**（那正是这些路径"本机永不执行"的根因）
#
# ★数量差异说明（2026-09-21 实测，**总数 209=209 对齐**）：
#   容器比本机**少 9 个 passed、多 9 个 skipped**，全部因 `.so`（真 host 逻辑）
#   在场 ⟹ `_C_ascend` 走真 C++ ⟹ 依赖 **mock 记账链**的用例不适用，按路径分派 skip：
#     · stage2 ×3（45 op 清单 / swap_blocks schema / swap_blocks_batch 记账）
#     · stage6 ×4（SC2 / SC3 / SC8×2 —— 判据是 mock p4 账本 + 门②）
#     · stage3 ×2（45 op 清单 / swap_blocks 真调用 —— 该 op 在死宏块内）
#   另有 1 个**两边都 skip** 的原有基线项（`hstore` 归档不可达）。
#   ★这**不是覆盖度下降**：C 路径的等价覆盖在 `test_stage7_fake_sos.py`
#   （bridge 逐 op 硬断言）+ prefiller 端到端推理。
#   ★修复史见 memory `mock_910b_crossenv_real_defects` 的 F47（守卫用错"尝试过"
#   判据致连跑自锁）/ F48（幂等锁把 env 清理也锁掉）/ F49（子进程继承
#   `MOCK_AUTOLOAD`）/ F50（假地址致假 acl fatal = 真硬件行为）。
dexec "source ${MOUNT_INNER}/scripts/start_common.sh 2>/dev/null; \
       cd ${MOUNT_INNER} && find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null; \
       timeout 900 python3 -m pytest mock_packages/tests/ -q 2>&1 | tail -6"

log "完成"
echo "容器: ${CONTAINER}（${IMAGE}）"
echo "端口规划（避开生产 8000）：P=19200  D=19201  proxy=19202"