"""pytest 全局配置：把 mock 运行时与 hardening 自身放进 sys.path。

路径解析集中在 ``tests/_paths.py``（支持 MOCK_PACKAGES / MOCK_RUNTIME_ROOT 覆盖）。

**两级 fixture 的生命周期是刻意的**：

- ``_attach_mock_once``（module 级）：挂接观测点。SPI 注册属于**环境状态**，
  不该每个用例清掉 —— 清了会导致 module 级的 ``v`` fixture（它只执行一次、
  里面调了 ``hardening.install()``）在 SPI 缺失时把校验器判成 NA 而跳过安装，
  后续用例就全是「DID NOT RAISE」的假失败。
- ``_reset_hardening_state``（function 级）：只清**记账**（违例 / 不可达维度 /
  MTP 豁免），不清 SPI。这两类状态混在一起清是典型的「单独跑过、一起跑失败」。
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

_HARDENING_ROOT = Path(__file__).resolve().parent.parent
if str(_HARDENING_ROOT) not in sys.path:
    sys.path.insert(0, str(_HARDENING_ROOT))

from _paths import MOCK_PACKAGES  # noqa: E402

if str(MOCK_PACKAGES) not in sys.path:
    sys.path.insert(0, str(MOCK_PACKAGES))

import pytest  # noqa: E402


def pytest_configure(config) -> None:  # noqa: ARG001
    """把路径信息打到报告头，环境问题一眼可见。"""
    config._metadata = getattr(config, "_metadata", {})
    config._metadata["mock_packages"] = str(MOCK_PACKAGES)


@pytest.fixture(scope="module", autouse=True)
def _attach_mock_once():
    """每个测试模块开始时挂接一次 mock 观测点。

    无 mock 的环境（如单独开发校验器）不报错 —— 此时相关校验器会记 NA，
    这正是要验证的降级路径。
    """
    from hardening import attach, spi

    try:
        attach.attach_mock()
    except Exception:  # noqa: BLE001
        pass

    if not any(spi.available().values()):
        pytest.skip("无 mock 观测点可用（需要 mock 运行时仓）", allow_module_level=True)

    yield


#: 需要兜底清理的 env 前缀（B 层测试会直接改这些且不还原）
_MANAGED_PREFIXES = (
    "MOCK_INJECT_", "MOCK_STRUCT_", "MOCK_VALIDATE", "MOCK_STRUCT_SIDECAR_DIR",
    "MOCK_OOB_STRICT", "MOCK_OOB_L1_LEDGER", "MOCK_OOB_L2_LEDGER",
    "MOCK_OOB_L2_REGIONS", "MOCK_OOB_L3_LEDGER",
)

#: 加严层的记账类复位函数（缺哪个就跳过哪个）
_RESETTERS = (
    "reset_violations",
    "reset_unreachable_dimensions",
    "reset_mtp_exemptions",
    "reset_local_structure",
    "reset_remote_declaration",
    "reset_cv10_ledger",
    "reset_cv11_ledger",
    "reset_cv12_ledger",
    "reset_cv13_pending",
)


def _snapshot_managed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if any(k.startswith(p) for p in _MANAGED_PREFIXES)}


def _restore_managed_env(snap: dict[str, str]) -> None:
    for k in list(os.environ):
        if any(k.startswith(p) for p in _MANAGED_PREFIXES) and k not in snap:
            del os.environ[k]
    for k, v in snap.items():
        os.environ[k] = v


def _reset_hardening_globals() -> None:
    """复位加严层与 mock 观测点的模块级全局（尽力而为，缺包跳过）。"""
    import hardening

    for name in _RESETTERS:
        fn = getattr(hardening, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001 - 单个复位失败不影响其它
                pass
    # 越界观测计数（L1/L2/L3）也是模块级全局，同在此复位
    for mod_name, fn_name in (
        ("mock_torch_npu.triton_cpu_kernels", "reset_oob_l1_count"),
        ("mock_acl", "reset_oob_l2_count"),
        ("mock_torch_npu.triton_cpu_kernels", "reset_oob_l3_count"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                fn()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(autouse=True)
def _isolate_global_state():
    """★autouse：每个用例前后兜底清理受管 env 与加严层全局。

    ★为什么必须做：B 层测试在 30+ 处直接 `os.environ[...] = ...` 设
    `MOCK_INJECT_*` 且**不还原**。不兜底 ⟹ 单跑全绿、连跑随机挂
    （实测：KV 传输用例被注入残留打成 `ret=-1`）。
    """
    env_snap = _snapshot_managed_env()
    _reset_hardening_globals()
    yield
    _restore_managed_env(env_snap)
    _reset_hardening_globals()
