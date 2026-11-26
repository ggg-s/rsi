"""``fla_npu`` 模块 stub（v0.30 适配 B9b）。

## 为什么需要（2026-10-10，容器内实测）

v0.30 的 vllm-ascend 在 **worker 初始化**时经
``vllm_ascend/patch/worker/__init__.py:39`` 加载 ``patch_qwen3_5``，后者
**模块级** `from vllm_ascend.ops.gdn import ...`（``ops/gdn.py:23``）又
**模块级无条件** `from fla_npu.ops.ascendc import (...)`（无 try/except）——
`fla_npu` 是昇腾 AscendC 的 flash-linear-attention 内核包，**本环境（不装 CANN）
与 199 全部容器（含 v0.23/v0.30 生产）都未安装**（实测
`glm52-official-p` / `19110-benchmark` / `dpv4-acc-stability-0930` 三容器
`import fla_npu` 均 ModuleNotFoundError）⟹ v0.30 在此环境
`ModuleNotFoundError: No module named 'fla_npu'` ⟹
`WorkerProc initialization failed` ⟹ EngineCore 起不来。

## 为什么可以 stub（对齐方案 B / 硬件边界 mock）

`fla_npu` 提供的全部是 **gdn / kda 系列 AscendC 内核**
（`causal_conv1d_*` / `*_gated_delta_rule` / `*_kda`），只被 **Qwen3.5 / Kimi /
GLM5-next** 等模型的注意力实现使用；**DSV4（本 mock 唯一目标）不触达**
（DSV4 走 MLA + DSA indexer，无 gdn/kda）。因此这些内核函数在 mock 下
**只需存在**（import 期不报错），返回值交给 ``MagicMock`` 承接即可 ——
与 ``mock_torch_npu`` 的 54 符号 stub 同一手法（硬件内核调用点是 mock 边界）。

## 命名与形态

真源码的 import 形态是 ``from fla_npu.ops.ascendc import <fn>`` ⟹ 解释器会
逐级 `import_module` 并在 ``sys.modules`` 查 ``fla_npu`` 与
``fla_npu.ops.ascendc`` 两个**全名** ⟹ 必须造**真 ModuleType** 并注册这两个
键（MagicMock 属性链不参与 import 系统）。
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

# ★从真源码（v0.30 vllm_ascend/ops/{gdn,kimi_kda,kda}.py 与
#   models/glm5next/ops/causal_conv1d.py）grep 出的**全部**被导入符号。
_ASCENDC_SYMBOLS = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "recurrent_gated_delta_rule",
    "chunk_gated_delta_rule_fwd",
    "chunk_kda_fwd",
    "recurrent_kda",
)


def _spec(name: str) -> ModuleSpec:
    """构造最小 ModuleSpec（让 importlib 认为该模块有 spec）。"""
    return ModuleSpec(name, loader=None)


def _make_pkg(name: str) -> ModuleType:
    """造一个包级 ModuleType（带 ``__path__`` 以允许子模块 import）。"""
    mod = ModuleType(name)
    mod.__spec__ = _spec(name)
    mod.__path__ = []  # type: ignore[attr-defined]
    return mod


def install() -> None:
    """注册 ``fla_npu`` 与 ``fla_npu.ops.ascendc`` 到 ``sys.modules``（幂等）。

    ★必须在任何 ``import vllm_ascend``（尤其 worker 初始化）**之前**调用。
    mock 侧在 ``bootstrap.install()`` 的 2.1b 步（torch_npu stub 之后、torch
    之前）装入 —— 本函数不依赖 torch，纯模块骨架。
    """
    if "fla_npu" in sys.modules and getattr(
        sys.modules["fla_npu"], "_mock_fla_npu", False
    ):
        return  # 已装（幂等）

    fla = _make_pkg("fla_npu")
    fla._mock_fla_npu = True  # type: ignore[attr-defined]  # 幂等标记
    ops = _make_pkg("fla_npu.ops")
    ascendc = ModuleType("fla_npu.ops.ascendc")
    ascendc.__spec__ = _spec("fla_npu.ops.ascendc")

    for sym in _ASCENDC_SYMBOLS:
        setattr(ascendc, sym, MagicMock(name=f"fla_npu.ops.ascendc.{sym}"))

    # 逐级挂载（否则 `fla_npu.ops` 中间层缺失，from-import 解析失败）
    ops.ascendc = ascendc
    fla.ops = ops

    sys.modules["fla_npu"] = fla
    sys.modules["fla_npu.ops"] = ops
    sys.modules["fla_npu.ops.ascendc"] = ascendc


def get_module() -> Any:
    """返回已装的 ``fla_npu`` 模块（未装则报错）。"""
    if "fla_npu" not in sys.modules:
        raise RuntimeError("fla_npu stub 未安装；请先调用 mock_fla_npu.install()")
    return sys.modules["fla_npu"]
