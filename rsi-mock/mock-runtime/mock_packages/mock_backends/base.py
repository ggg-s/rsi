"""硬件后端的契约定义。

## 什么是「硬件后端」

mock 要做的事只有一件：**让不依赖真硬件也能执行上层框架的真实代码**。
「后端」就是「把某一家硬件换成 CPU 等价实现」的那一组替身。

当前实现：:mod:`mock_backends.ascend`（华为昇腾 910B）。
可扩展方向：昇腾 950、NVIDIA CUDA、平头哥含光等 —— 只要提供本文件列出的能力。

## 上层（vllm / vllm-ascend）需要的能力

这些能力是**被替身对象要提供的**，不是「后端要实现的接口方法」——
因为替身往往是模块级 monkey-patch，用函数接口描述反而不如直接列出清单清楚。

| 能力 | 含义 | 缺失后果 |
|---|---|---|
| `operators` | 设备算子调用（`torch.ops.<vendor>.*`） | 前向计算全部失败 |
| `memory` | 显存分配与水位查询 | 无法建 KV cache |
| `comm` | 集合通信（allreduce / allgather / send-recv） | TP/DP/EP 无法工作 |
| `ipc` | 跨进程张量与数据面传输 | P/D 分离无法工作 |
| `device_query` | 设备信息查询（`npu-smi` / `cuda-smi` 等价物） | 启动期探测失败 |
| `runtime_objects` | Event / Stream / Graph 等运行时对象 | 异步执行与图捕获失败 |
| `custom_ops` | 框架自定义算子（`_C_*` 扩展） | 特定优化路径失败 |
| `weight_loading` | 权重加载路径（含量化打包） | 模型加载失败 |

## 后端如何被选中

环境变量 ``MOCK_BACKEND``（默认 ``ascend``）。:func:`mock_backends.current` 据此
返回已注册的后端；未注册则抛错并列出可选后端。

## 扩展一个新后端要做什么

1. 新建 ``mock_backends/<name>.py``，实现一个 :class:`HardwareBackend` 实例
2. 在 ``mock_backends/__init__.py`` 的 ``_BUILTIN`` 里登记
3. 提供上表能力的替身（照 ``ascend`` 的包结构组织即可）
4. 用 ``MOCK_BACKEND=<name> python -m mock_backends.verify`` 自检能力齐备性

详见仓库根目录 ``EXTENDING.md``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

#: 上层需要的能力全集。新增能力要同步更新 ``EXTENDING.md`` 的能力表。
CAPABILITIES: Final[tuple[str, ...]] = (
    "operators",
    "memory",
    "comm",
    "ipc",
    "device_query",
    "runtime_objects",
    "custom_ops",
    "weight_loading",
)


@dataclass(frozen=True)
class BackendInfo:
    """后端的静态描述。用于自检、日志与文档生成。"""

    name: str
    vendor: str
    description: str
    #: 能力名 -> 承载该能力的模块路径列表。空列表表示该后端未提供此能力。
    provides: dict[str, list[str]] = field(default_factory=dict)
    #: 已知限制（对使用者如实披露，不要隐藏）
    limits: tuple[str, ...] = ()

    def missing(self) -> list[str]:
        """返回本后端未提供的能力名（按 :data:`CAPABILITIES` 顺序）。"""
        return [c for c in CAPABILITIES if not self.provides.get(c)]


@runtime_checkable
class HardwareBackend(Protocol):
    """硬件后端协议。

    实现者只需提供 :attr:`info`（静态描述）与 :meth:`install`（装配动作）。
    能力齐备性由 :meth:`info` 的 ``provides`` 声明，用
    :func:`mock_backends.verify_capabilities` 校验声明与实际情况是否一致 ——
    **声明错了比不声明更坏**，所以自检是必须的而不是可选的。
    """

    @property
    def info(self) -> BackendInfo:
        """后端的静态描述。"""
        ...

    def install(self, *, watermark_gb: float | None = None, strict: bool = True) -> None:
        """装配本后端的所有替身。

        Args:
            watermark_gb: 逻辑显存水位（GB）。``None`` 表示读环境变量/用默认值。
            strict: 若目标库已被导入则报错（默认），否则仅告警。
        """
        ...


__all__ = ["CAPABILITIES", "BackendInfo", "HardwareBackend"]
