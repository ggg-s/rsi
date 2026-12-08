"""mock_hcom: HCCL 两层拦截（E1/E2）+ NPU UUID（G5）。

由 ``mock_bootstrap.install()`` 步 2.6 调用。
"""

from __future__ import annotations

from . import collective_parity, dist_backend, hccl_intercept, ledger, pyhccl_stub, uuid


def install_pyhccl_stub() -> None:
    """E1：把 pyhccl 的 6 个 C 函数替换为 Python 实现（含真归约）。"""
    pyhccl_stub.install()


def install_ledger() -> None:
    """E3：把 HCCL 组生命周期接到 pyhccl comm 的 init/destroy 上（CV4 依据）。

    ★为什么接在 pyhccl comm 层而不是 ``sleep_mem_optimized``（主代理亲验决策）：

    ``sleep_mem_optimized.HcclSleepWakeupManager`` 的真实现依赖
    ``vllm.distributed.parallel_state._groups`` + ``GroupCoordinator.destroy_hccl()``
    ——后者是 ``patch_distributed.py:230`` 给 ``GroupCoordinator`` 打的**方法**，
    且其内部走 ``torch.distributed.destroy_process_group``。mock 下无真 PG
    ⟹ patch 该方法等于**空记账**（没有真组可销）。

    而 ``pyhccl_stub`` 的 ``py_hccl_comm_init_root_info`` / ``py_hccl_comm_destroy``
    是**真源码必经的 C 函数替换点**（6 函数之一，亲验 ``hccl_intercept.py``）
    ⟹ 挂在这里可保证"任何真建组/销组动作都被记账"，与真执行次数一一对应。
    """
    ledger.install_hooks(pyhccl_stub)


def install_pg_hccl() -> None:
    """E2：真 ``libhccl.so`` 永不加载（HCCL_SO_PATH env + ctypes.CDLL 两层）。"""
    hccl_intercept.install()


def install_npu_uuid() -> None:
    """G5：patch ``npu_ipc_engine.npu_generate_uuid``（依赖缺失的 ``torch.accelerator``）。"""
    uuid.install()


def install_dist_backend() -> None:
    """F6：补 ``torch.distributed.is_hccl_available``。

    ★为什么属本模块：该符号由**真 torch_npu 抬高 torch 后端时注入**
    ⟹ 与"我们替掉了 torch_npu"是同一件事，归 HCCL 层最贴切。
    详见 `dist_backend.py` 模块 docstring（含语义判据）。
    """
    dist_backend.install()


def install_collective_parity() -> None:
    """CV9：安装跨 rank 集合通信一致性账本挂点（零开销，启用 `MOCK_COLLECTIVE_PARITY_DIR` 或内存模式时生效）。"""
    collective_parity.install()


def install() -> None:
    """便捷入口：E2 + E1 + E3 + G5 + F6 一起装（顺序：先 env 再替换函数）。

    ★每步的 import/属性缺失均已在其内部静默容错（``vllm_ascend`` 未装时不炸），
    使 ``mock_bootstrap.install()`` 在裸环境也能走完（与 ``bypass.py`` 策略一致）。

    ★顺序约束（2026-09-18 阶段 3）：``install_ledger()`` 必须在
    ``install_pyhccl_stub()`` **之后**——ledger 要包装 stub 里的 2 个 Python 函数，
    若 stub 未装则无处可挂（ledger 内部对此容错，但顺序反了会静默失去记账）。
    """
    install_pg_hccl()
    install_pyhccl_stub()
    install_ledger()
    install_npu_uuid()
    install_dist_backend()
    install_collective_parity()


__all__ = [
    "install", "install_pyhccl_stub", "install_pg_hccl", "install_ledger",
    "install_npu_uuid", "install_dist_backend", "install_collective_parity",
    "collective_parity", "hccl_intercept", "ledger", "pyhccl_stub", "uuid", "dist_backend",
]