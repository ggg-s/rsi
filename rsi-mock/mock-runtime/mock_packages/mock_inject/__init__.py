"""mock_inject: G1/G2/G3/G4 旁路 + **I 组故障注入框架**。

``install()`` 由 ``mock_bootstrap.install()`` 步 2.8 调用：
- G1/G3 四项旁路：B5 自定义算子装载环境 / B9 tbe 编译跳过 / G3 IRQ 绑定短路 / B8 假 npu-smi
- G2 四项旁路：B6 图编译（npugraph_ex/torchair）/ B7 profiling / B12 xlite / B14 调试监控
- G4 四项旁路：B2 `local.hstore` / B10 `buddy_allocator` / B11 `npu_ipc_engine` / B13 `batch_invariant`
- **I 组故障注入框架**（``faults``，2026-09-22 实装）：env 驱动 + 计数 + 日志契约

★I 组的分工：``faults`` 只提供**查询 API**（``should_inject`` / ``tick`` /
``rate_hit``），**注入点本身**由 FI-L1/L2/L3 各层实现自己调用它。
这样"是否注入"与"在哪注入"解耦 —— 加新注入点不改本框架。
"""

from __future__ import annotations

from . import bypass, force_moe_comm, g2_bypass, g4_bypass, submit_fail


def install_bypass() -> None:
    """装 G1/G2/G3/G4 旁路（顺序：env 先行，PATH 最后覆盖）。

    ★这几项是 **mock 能在无 CANN 环境启动的必要适配**，不是加严能力：
    缺 B5（清 ASCEND_OPP_PATH）则 DSV4 起不来；缺 B8（假 npu-smi）则
    `get_chip_type` 抛 FileNotFoundError；缺 G4（`local.hstore` 等）则
    mooncake 侧模块级 import 直接 ImportError。⟹ 无条件装。
    """
    bypass.bootstrap_custom_op_env()
    bypass.install_tbe_bypass()
    bypass.install_irq_bypass()
    bypass.install_fake_npu_smi()
    g2_bypass.install()
    g4_bypass.install()
    force_moe_comm.install()


def install_faults() -> None:
    """装 I 组故障注入框架（**加严能力**，MOCK_HARDENING=1 才调）。

    ★I1：注入框架只回显 env（未设 MOCK_INJECT_* 时零行为，遵守契约 1）。
    """
    from . import faults

    faults.install()
    submit_fail.install()


def install() -> None:
    """装全部（旁路 + 注入框架）。保留以兼容既有调用方 / 测试。"""
    install_bypass()
    install_faults()


__all__ = [
    "install",
    "install_bypass",
    "install_faults",
    "bypass",
    "force_moe_comm",
    "g2_bypass",
    "g4_bypass",
    "submit_fail",
]