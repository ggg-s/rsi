"""硬件后端注册表：让 mock 支持多家硬件。

当前只有一个内置后端 ``ascend``（昇腾 910B）。要接 950 / NVIDIA / 平头哥，
照 :mod:`mock_backends.ascend` 写一份 ``<vendor>.py`` 并在 :data:`_BUILTIN` 登记。

## 用法

```python
from mock_backends import current, registry

print(registry())          # 当前可用的后端
backend = current()        # 按 MOCK_BACKEND（默认 ascend）取后端
backend.install()          # 等价于 mock_bootstrap.install()

print(backend.info.missing())   # 本后端未提供的能力（应为空；空不代表完备，见 limits）
```

## 为什么不重写装配流程

装配顺序（``mock_bootstrap`` 里的 2.1~2.10）是经大量实测调校出来的 ——
顺序错了会表现为「启动成功但拦截静默失效」这类最难排查的问题。
所以后端抽象只做「声明 + 选择 + 自检」，不改既有顺序；
新后端若装配方式差异大，可以在自己的 ``install`` 里完全独立实现。
"""

from __future__ import annotations

import logging
import os
from typing import Final

from .base import CAPABILITIES, BackendInfo, HardwareBackend

logger = logging.getLogger("mock_backends")

#: 内置后端：name -> 工厂（延迟导入，避免循环依赖）。
_BUILTIN: Final[dict[str, str]] = {
    "ascend": "mock_backends.ascend:get_backend",
}

#: 后端名列表（静态，供错误信息使用；真实可用性以 :func:`registry` 为准）。
KNOWN = tuple(_BUILTIN)


def _load(name: str) -> HardwareBackend:
    import importlib

    target = _BUILTIN.get(name)
    if target is None:
        raise KeyError(
            f"未注册的硬件后端 {name!r}；已内置 {sorted(_BUILTIN)}。"
            f"新增后端见 mock_backends/base.py 模块文档。"
        )
    module_path, _, attr = target.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, attr)()


def current(name: str | None = None) -> HardwareBackend:
    """按 ``MOCK_BACKEND`` 环境变量（或其参数覆盖）返回后端实例。

    Args:
        name: 后端名。``None`` 时读 ``MOCK_BACKEND``，缺省 ``ascend``。

    Raises:
        KeyError: 后端未注册。
    """
    resolved = name or os.environ.get("MOCK_BACKEND", "ascend")
    return _load(resolved)


def registry() -> dict[str, str]:
    """列出内置后端及其实现在哪个模块。"""
    return dict(_BUILTIN)


def verify_capabilities(name: str | None = None) -> tuple[bool, list[str]]:
    """自检：后端声明提供的模块是否真的可导入。

    **声明了却导不进来，比不声明更坏** —— 使用方会以为该能力可用。
    本函数把这种错误在启动前暴露出来。

    Args:
        name: 后端名；``None`` 时读 ``MOCK_BACKEND``。

    Returns:
        ``(是否全部可导入, 失败的模块路径列表)``。

    Note:
        只校验「模块能导入」，不校验「行为正确」—— 后者必须靠测试。
        且导入本身可能触发 mock 装配的副作用，故本函数应在**独立进程**里用
        （``python -m mock_backends.verify``）。
    """
    import importlib

    backend = current(name)
    broken: list[str] = []
    for capability, modules in sorted(backend.info.provides.items()):
        for module_path in modules:
            # ``mock_bin/npu-smi`` 这类非 Python 资产跳过导入校验
            if not module_path.replace("/", ".").replace("-", "_").isidentifier():
                continue
            try:
                importlib.import_module(module_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "能力 %s 声明的模块 %s 导入失败：%s", capability, module_path, exc
                )
                broken.append(module_path)
    return (not broken, broken)


__all__ = [
    "CAPABILITIES",
    "BackendInfo",
    "HardwareBackend",
    "KNOWN",
    "current",
    "registry",
    "verify_capabilities",
]
