"""解析「mock 仓」与「加严仓」的位置（脚本共用）。

★两仓边界：加严仓的脚本经常要读 **mock 仓**里的上游源码归档
（`vllm_src/` / `vllm_ascend_src/`）与运行产物。写死本机绝对路径会让脚本
换台机器就废；统一按下列优先级解析：

1. ``MOCK_RUNTIME_ROOT`` —— 显式给 mock 仓根（最可靠）
2. ``MOCK_REAL_SRC_ROOT`` —— 只要源码归档所在目录
3. 同级目录 ``../repoA_mock_runtime`` —— 两仓并列布局
4. 本仓根 —— 单仓布局（两仓没分开时）

解析不到就抛错并说明怎么设，避免静默拿到错路径把「环境没配」当成「代码有病」。
"""

from __future__ import annotations

import os
from pathlib import Path

HARDENING_REPO: Path = Path(__file__).resolve().parent.parent


def _candidates() -> list[Path]:
    out: list[Path] = []
    for env in ("MOCK_RUNTIME_ROOT", "MOCK_REAL_SRC_ROOT"):
        v = os.environ.get(env)
        if v:
            out.append(Path(v))
    out.append(HARDENING_REPO.parent / "repoA_mock_runtime")
    out.append(HARDENING_REPO)
    return out


def mock_repo() -> Path:
    """mock 仓根（含 `mock_packages/`）。"""
    for cand in _candidates():
        if (cand / "mock_packages").is_dir():
            return cand
    tried = "\n".join(f"  - {c}" for c in _candidates())
    raise RuntimeError(
        "找不到 mock 仓根（需要其下有 mock_packages/）。已尝试：\n"
        f"{tried}\n"
        "请设置 MOCK_RUNTIME_ROOT=<mock仓根> 或 MOCK_REAL_SRC_ROOT=<含 vllm_src 的目录>。"
    )


def src_roots() -> list[tuple[str, str]]:
    """coverage json 里的容器路径前缀 → 本机路径（长前缀优先）。"""
    root = str(mock_repo())
    return [
        ("/mock_910b/vllm_ascend_src/vllm_ascend",
         os.path.join(root, "vllm_ascend_src/vllm_ascend")),
        ("/mock_910b/vllm_src/vllm", os.path.join(root, "vllm_src/vllm")),
        ("/mock_910b/vllm_ascend_src", os.path.join(root, "vllm_ascend_src")),
        ("/mock_910b/vllm_src", os.path.join(root, "vllm_src")),
    ]


__all__ = ["HARDENING_REPO", "mock_repo", "src_roots"]
