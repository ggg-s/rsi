"""G1/G3/G2 旁路（自定义算子装载 / 设备查询 / IRQ 短路 / 图捕获等）。

依据（主代理亲验）：
- **G1（B5）**：``ASCEND_OPP_PATH`` 不指向真 OPP（DSV4 必经）—— ``bootstrap_custom_op_env``
- **G1（B9）**：tbe 算子编译静默跳过 —— ``install_tbe_bypass``
- **G3（CP50）**：IRQ 绑定短路，**不写 mock 模拟代码**（防误写宿主 ``/proc/irq``）——
  ``bind_npu_irq`` 是 ``vllm_ascend/cpu_binding.py:702`` 的**方法**，由 ``:792 run_all()`` 调用
- **G3（B8）**：假 ``npu-smi``（``mock_bin/npu-smi``）注入 PATH
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

_MOCK_BIN = Path(__file__).resolve().parent.parent.parent / "mock_bin"


# --- G1: B5 自定义算子装载环境（不触真 CANN）---

def bootstrap_custom_op_env(*_args, **_kwargs) -> None:
    """B5：清掉指向真 CANN/OPP 的环境变量（deepseek_v4 必经）。"""
    for var in ("ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_HOME_PATH"):
        os.environ.pop(var, None)


# --- G1: B9 tbe 算子编译旁路 ---

def install_tbe_bypass() -> None:
    """B9：tbe 算子编译静默跳过（只 patch 编译相关函数，不 patch tbe 模块级）。"""
    try:
        import mock_tbe.tikcpp  # type: ignore

        mock_tbe.tikcpp.compile_op = MagicMock(name="mock_tbe.compile_op")
    except ImportError:
        # mock_tbe 不存在时，直接注册 sys.modules 假包
        import sys
        import types

        tbe = types.ModuleType("mock_tbe")
        tbe.__path__ = []  # type: ignore[attr-defined]
        tikcpp = types.ModuleType("mock_tbe.tikcpp")
        tikcpp.compile_op = MagicMock(name="mock_tbe.compile_op")
        tbe.tikcpp = tikcpp  # type: ignore[attr-defined]
        sys.modules.setdefault("mock_tbe", tbe)
        sys.modules.setdefault("mock_tbe.tikcpp", tikcpp)


# --- G3: IRQ 绑定短路（★防误写宿主 /proc/irq）---

def install_irq_bypass() -> None:
    """短路 IRQ 绑定：monkey-patch ``bind_npu_irq`` + 兜底堵 ``open()`` 写 ``/proc/irq``。

    ★真实位置（主代理亲验 ``cpu_binding.py:702-786``）：
    ``vllm_ascend.cpu_binding.CpuBinding.bind_npu_irq``（方法，带 self），
    由 ``CpuBinding.run_all()``（``cpu_binding.py:792``）调用。

    ★★2026-09-18 修正（验证代理 FAIL-2，主代理亲验后重写）：

    原实装设了一个**真源码里根本不存在的** env var ``VLLM_ASCEND_DISABLE_IRQ_BINDING``
    （``grep -rn DISABLE_IRQ_BINDING vllm_ascend_src/`` 零命中）——属自造噪音，
    且对应测试只断言"自己刚设的变量"，是同义反复。**已删除该 env var**。

    真保护链（逐层，主代理亲验）：

    1. ``:703`` ``_reserve_irq_cpus()`` 失败 → return（Ascend 950 等）
    2. ``:707`` ``if not os.access("/proc/irq", os.W_OK): return``
       ★**本机/特权容器下 `/proc/irq` 可写 → 这层拦不住**（实测 `test -w /proc/irq` 通过）
    3. ``:712-716`` NPU 无 CPU 池 → return
    4. ``:750-758`` ``npu-smi info -t board`` 解析 ``PCIe Bus Info`` → 假 npu-smi
       对该子命令 exit 0 无输出 → ``pci_addr`` 空 → return（**mock 下实际靠这层挡住**）
    5. ``:760`` ``/sys/bus/pci/devices/<addr>/msi_irqs/`` 不存在 → return
    6. ``:785-789`` 最终写 ``/proc/irq/<id>/smp_affinity`` ⟵ **唯一危险动作**

    故本函数做**双保险**：

    - 主：patch ``bind_npu_irq`` 为 no-op（vllm_ascend 可导入时）
    - 兜底：patch ``builtins.open``，拒绝以写模式打开 ``/proc/irq/<n>/smp_affinity``
      （即便主层因 import 时序失效，也不可能误写宿主 IRQ 亲和性）
    """
    _install_irq_open_guard()
    try:
        import vllm_ascend.cpu_binding as _cb

        _cb.CpuBinding.bind_npu_irq = lambda self: None  # type: ignore[assignment]
    except (ImportError, AttributeError, ModuleNotFoundError):
        pass  # vllm_ascend 未装时跳过（bootstrap 早期）——兜底 open 守卫已生效


def _install_irq_open_guard() -> None:
    """兜底守卫：拦截对 ``/proc/irq/<n>/smp_affinity`` 的写打开（幂等）。

    ★这是**防误写宿主的最后一道闸**：不依赖 vllm_ascend 是否可导入。
    """
    import builtins

    if getattr(builtins.open, "_mock_irq_guard", False):
        return  # 已装

    _orig_open = builtins.open

    def _guarded_open(file, mode="r", *args, **kwargs):
        try:
            path = os.fspath(file)
        except TypeError:
            path = None
        if path is not None and isinstance(mode, str) and any(c in mode for c in "wax+"):
            p = str(path)
            if p.startswith("/proc/irq/") and p.endswith("smp_affinity"):
                # 拒绝写：返回一个丢弃写入的哑句柄（不抛错，避免上层逻辑复杂化）
                import io

                return io.StringIO()
        return _orig_open(file, mode, *args, **kwargs)

    _guarded_open._mock_irq_guard = True  # type: ignore[attr-defined]
    builtins.open = _guarded_open  # type: ignore[assignment]


# --- G3: B8 假 npu-smi 注入 PATH ---

def install_fake_npu_smi() -> None:
    """把 ``mock_bin`` 置于 PATH 首位，使 ``npu-smi`` 解析到假脚本。

    ★自愈可执行位：镜像/拷贝/解包若丢了 +x，``which``/``exec`` 会静默找不到该脚本，
    表现为 ``setup.py::get_chip_type`` 探测失败 → 装包报 ``RuntimeError``。此处补位。
    """
    script = _MOCK_BIN / "npu-smi"
    if script.is_file() and not os.access(script, os.X_OK):
        script.chmod(0o755)
    cur = os.environ.get("PATH", "")
    mock_bin = str(_MOCK_BIN)
    if mock_bin not in cur.split(os.pathsep):
        os.environ["PATH"] = f"{mock_bin}{os.pathsep}{cur}"


__all__ = [
    "bootstrap_custom_op_env",
    "install_tbe_bypass",
    "install_irq_bypass",
    "install_fake_npu_smi",
]