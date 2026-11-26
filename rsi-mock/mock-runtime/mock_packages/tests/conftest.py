"""全局测试隔离（★对抗审查 #8：注入/结构全局状态跨文件无强制清理）。

**问题**（2026-09-24 对抗审查 #8 实测 CONFIRMED）：
阶段 8 的注入测试在 30+ 处直接 `os.environ[...] = ...` 设 `MOCK_INJECT_*`，
**不还原**；结构校验（CV7）的 `_STRUCT_SNAPSHOT` / `_STRUCT_DECLARATION*` /
`_UNREACHABLE_DIMENSIONS` 等模块级全局也靠**各测试文件自觉** reset。
⟹ 单跑全绿、连跑随机挂（实测：本目录连跑时 CV7 用例被阶段 8 的注入残留
（`MOCK_INJECT_RDMA_FAIL_AT_CALL`）打成"传输返 -1"而失败）。

**修法**：`conftest.py` 级 autouse fixture，在**每个用例前后**：
1. 快照 `MOCK_INJECT_*` 全部键值 + `MOCK_STRUCT_*`，用后**精确还原**（新增的
   键删除、改过的键复原）——只在**本目录**生效，不影响仓库其它测试目录。
2. 复位 mock_validate 的模块级全局（结构快照/声明/不可达维度/违例）。
   ★**尽力而为**：`mock_validate` 未导入则跳过（不因缺包而 ERROR）。

★为什么用 `os.environ` 快照而非 `monkeypatch`：`monkeypatch` 只还原它**自己**
设的键；这些测试是**直接**改 `os.environ`（不经过 monkeypatch）⟹ 必须自己
快照/还原。且 env 是**全进程**状态，跨用例不可见 ⟹ 必须在 fixture 层兜。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ★把 `mock_packages/` 放进 sys.path：测试既可能从包目录外跑
# （`pytest mock_packages/tests/`），也可能从包目录内跑（`pytest tests/`）。
# 后者靠 CWD 就能 import，前者不能 ⟹ 这里统一兜住，避免"换个跑法就 ImportError"。
_PKGS_DIR = str(Path(__file__).resolve().parent.parent)
if _PKGS_DIR not in sys.path:
    sys.path.insert(0, _PKGS_DIR)

import pytest

# 需要兜底清理的**前缀**（本目录测试会直接改这些，且不还原）
_MANAGED_PREFIXES = ("MOCK_INJECT_", "MOCK_STRUCT_", "MOCK_VALIDATE",
                     "MOCK_STRUCT_SIDECAR_DIR", "MOCK_OOB_STRICT", "MOCK_OOB_L1_LEDGER",
                     "MOCK_OOB_L2_LEDGER", "MOCK_OOB_L2_REGIONS", "MOCK_OOB_L3_LEDGER")


def _snapshot_managed_env() -> dict[str, str]:
    """快照所有受管前缀的 env 键值。"""
    return {k: v for k, v in os.environ.items()
            if any(k.startswith(p) for p in _MANAGED_PREFIXES)}


def _restore_managed_env(snap: dict[str, str]) -> None:
    """把受管前缀的 env **精确还原**到快照状态（新增键删除、改过的复原）。"""
    for k in list(os.environ):
        if any(k.startswith(p) for p in _MANAGED_PREFIXES) and k not in snap:
            del os.environ[k]
    for k, v in snap.items():
        os.environ[k] = v


def _reset_mock_validate_globals() -> None:
    """复位 `mock_validate` 的模块级全局（尽力而为，缺包则跳过）。"""
    try:
        import mock_validate as mv  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - 未装则无需清理
        return
    for name in ("reset_local_structure", "reset_remote_declaration",
                 "reset_unreachable_dimensions", "reset_violations"):
        fn = getattr(mv, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001 - 单个复位失败不影响其它
                pass
    # ★L1（越界显式化）观测计数也是模块级全局 ⟹ 同在此复位（缺包则跳过）。
    try:
        import mock_torch_npu.triton_cpu_kernels as tck  # noqa: PLC0415
        tck.reset_oob_l1_count()
    except Exception:  # noqa: BLE001
        pass
    # ★L2（显存搬运观测）观测计数同理复位（缺包则跳过）。
    try:
        import mock_acl  # noqa: PLC0415
        mock_acl.reset_oob_l2_count()
    except Exception:  # noqa: BLE001
        pass
    # ★L3（元素级取址异常观测）观测计数同理复位（缺包则跳过）。
    try:
        import mock_torch_npu.triton_cpu_kernels as tck3  # noqa: PLC0415
        tck3.reset_oob_l3_count()
    except Exception:  # noqa: BLE001
        pass


@pytest.fixture(autouse=True)
def _isolate_global_state():
    """★autouse：每个用例前后兜底清理受管的 env 与 mock_validate 全局。

    ★范围**只**覆盖 `MOCK_INJECT_*` / `MOCK_STRUCT_*` / `MOCK_VALIDATE` ——
    不碰其它 env（避免干扰 `MOCK_FAST_WEIGHT_LOAD` 等无关开关的既有用法）。
    """
    env_snap = _snapshot_managed_env()
    _reset_mock_validate_globals()
    yield
    _restore_managed_env(env_snap)
    _reset_mock_validate_globals()
