"""解析 mock 运行时仓的位置。

加严层与 mock 运行时是两个独立仓，测试却需要 mock 的包才能跑（观测点要从 mock 取）。
本模块集中处理「mock 仓在哪」，避免每个测试文件各猜一遍路径。

**优先级**（先命中先用）：

1. ``MOCK_PACKAGES`` —— 直接给 ``mock_packages`` 目录
2. ``MOCK_RUNTIME_ROOT`` —— 给 mock 仓根，取其下 ``mock_packages``
3. ``../mock-runtime/mock_packages`` —— 共享仓布局（同一仓库下两个顶层目录）
4. ``../repoA_mock_runtime/mock_packages`` —— 本地两仓并列的布局
5. ``../mock_packages`` —— 原单仓布局（两仓还没分开时）

找不到就抛错，并说明怎么设置 —— 静默回退到错误路径会让测试以「ImportError」失败，
把「环境没配」误报成「代码有 bug」。
"""

from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # <hardening>/tests
_HARDENING_ROOT = _HERE.parent                   # <hardening>


def _candidates() -> list[Path]:
    out: list[Path] = []

    env_pkgs = os.environ.get("MOCK_PACKAGES")
    if env_pkgs:
        out.append(Path(env_pkgs))

    env_root = os.environ.get("MOCK_RUNTIME_ROOT")
    if env_root:
        out.append(Path(env_root) / "mock_packages")

    # 共享仓布局：/…/{mock-runtime, mock-hardening}
    out.append(_HARDENING_ROOT.parent / "mock-runtime" / "mock_packages")
    # 本地两仓并列：/…/mock_split/{repoA_mock_runtime, repoB_hardening}
    out.append(_HARDENING_ROOT.parent / "repoA_mock_runtime" / "mock_packages")
    # 原单仓布局：/…/mock_910b/mock_packages
    out.append(_HARDENING_ROOT / "mock_packages")
    out.append(_HARDENING_ROOT.parent / "mock_packages")

    return out


def _resolve_packages() -> Path:
    for cand in _candidates():
        if (cand / "mock_bootstrap").is_dir():
            return cand
    tried = "\n".join(f"  - {c}" for c in _candidates())
    raise RuntimeError(
        "找不到 mock 运行时的 mock_packages 目录。已尝试：\n"
        f"{tried}\n"
        "请设置环境变量 MOCK_PACKAGES=<mock仓>/mock_packages，"
        "或 MOCK_RUNTIME_ROOT=<mock仓根>。"
    )


#: mock 运行时仓的 mock_packages 目录（已 sys.path 注入由 conftest 完成）
MOCK_PACKAGES: Path = _resolve_packages()

#: mock 运行时仓根（部分测试要读仓内脚本 / 假权重生成器）
REPO_ROOT: Path = MOCK_PACKAGES.parent

#: mock 仓的启动脚本目录（`start_*.sh` 等 —— E2E 用具在那边）
MOCK_SCRIPTS: Path = REPO_ROOT / "scripts"

#: 加严仓根（本仓）
HARDENING_ROOT: Path = _HARDENING_ROOT

#: 加严仓脚本目录（验收 / 覆盖 / 风险闭环脚本 —— 它们不是 mock 运行时的一部分）
HARDENING_SCRIPTS: Path = HARDENING_ROOT / "scripts"

__all__ = [
    "MOCK_PACKAGES",
    "REPO_ROOT",
    "MOCK_SCRIPTS",
    "HARDENING_ROOT",
    "HARDENING_SCRIPTS",
]
