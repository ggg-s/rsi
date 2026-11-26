"""F1（part 1/2）：``mooncake.engine`` 遮蔽模块。

真 ``mooncake.engine`` 是 **C++ pybind11 扩展**（`lib/mooncake_full/engine.so`），
`TransferEngine.initialize(..., "ascend", ...)` 会 dlopen **`ascend_transport.so`**
→ `adxl::AdxlEngine` → `libcann_hixl.so`/`libhcomm.so` → **真 910B 片上网口**。

⟹ mock 必须**整包遮蔽**：真包**永不 import**（`assert __file__ is None`）。

**★为什么不能"先 import 真包再 patch"**：`import mooncake.engine` 本身就会加载
`engine.so` → 触发 `ascend_transport.so` 的 `dlopen` 链 → 可能已触硬件。
遮蔽必须**发生在任何 import 之前**（`mock_bootstrap.install()` 步 2.5）。

**★覆盖清单依据**（doc 26 §6 + 主代理亲验，2026-09-18）：

| 真调用点 | 文件:行 | mock 提供物 |
|---|---|---|
| `from mooncake.engine import TransferEngine` | `mooncake_hybrid_connector.py:23` 等 4 处 | :data:`TransferEngine` |
| `TransferEngine()` + `.initialize()` + `.register_memory()` | `mooncake_transfer_engine.py:24,26,37` | F2 `MockTransferEngine` |
| `TransferEngineConfig` | 真 pybind 导出的配置类 | `MagicMock` |
"""

from __future__ import annotations

from unittest.mock import MagicMock

from .fake_engine import MockTransferEngine, get_transfer_engine, reset_transfer_engines

__all__ = [
    "TransferEngine", "TransferEngineConfig",
    "MockTransferEngine", "get_transfer_engine", "reset_transfer_engines",
    "get_unmocked_calls",
]

# ★真源码 `from mooncake.engine import TransferEngine` 取的是**类**（不是实例）
TransferEngine = MockTransferEngine

# 真 engine.so 导出的一组配置/枚举类型；mock 用 MagicMock 兜住任何属性访问
TransferEngineConfig = MagicMock(name="mooncake.engine.TransferEngineConfig")
TransferEngineConfig.__qualname__ = "TransferEngineConfig"

# 防御性兜底：真 module 若被上游 `dir()` 遍历，不应抛错
# ★A7 修正（2026-09-18）：兜底**同时记账**，避免"静默掩盖接口不符"。
_UNMOCKED_CALLS: list[str] = []


def __getattr__(name: str):  # noqa: D105
    """未显式提供的 engine 属性返回 MagicMock（防硬崩）+ **记账**（A7）。"""
    if name.startswith("__"):
        raise AttributeError(name)
    _UNMOCKED_CALLS.append(f"mooncake.engine.{name}")
    m = MagicMock(name=f"mooncake.engine.{name}")
    globals()[name] = m
    return m


def get_unmocked_calls() -> list[str]:
    """返回被兜底接住的未实现 engine 属性名（测试读：应为空）。"""
    return list(_UNMOCKED_CALLS)