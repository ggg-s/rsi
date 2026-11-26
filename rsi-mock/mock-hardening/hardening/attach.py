"""把 mock 运行时挂接为加严层的观测点提供者。

## 依赖方向

**唯一允许方向是 `hardening → mock`；反向 `mock → hardening` 一律禁止。**

mock 仓完全不知道加严层的存在 —— 它只负责让 vllm 跑起来。加严层在启动时
主动探测「周围有没有 mock」，有就挂上去观测，没有就用真机能提供的那部分
观测点（通常更少），再没有就判定为 NA。

这样两条线可以独立迭代：

- mock 仓可以扩展 950 / NVIDIA / 平头哥 后端，加严层不用改；
- 加严层可以加新的校验器，mock 仓不用改；
- 加严层也能在真实硬件上跑，损失的是需要内部挂点的那部分检测能力。

## 用法

在装完 mock 之后（同一进程内）：

```python
from hardening import attach, install

if attach.attach_mock():
    install()        # 校验器挂到 mock 的扩展点上
else:
    install()        # 无 mock：全部记 NA，不崩
```

## 能力对照

| 观测点 | mock 提供者 | 该观测点支撑的校验项 |
|---|---|---|
| `kv_contract` | `mock_mooncake.contract` | CV1 内容 / CV2 身份时序 / CV3 顺序 / CV4b 寻址 / CV7 结构 |
| `comm_ledger` | `mock_hcom.ledger` | HCCL 建/销/存量账本等式（H7 / CV6 恢复） |
| `runtime_pool` | `mock_torch_npu.npu_runtime` | 事件/流对象池存活数（池耗尽类注入的判定） |
| `offload_hook` | `mock_torch_npu.p4_ops` | CV8 offload 换出决策 |
| `engine_probe` | `mock_mooncake.fake_engine` | 内容校验在真搬现场取源字节（CV1 的落地手段） |

真机上后四类通常不可得，`kv_contract` 需插桩才可能得 —— 这就是「真机损失检测能力」
的具体形态。哪些检查项会因此变 NA，见各校验器内部的 `spi.na(...)` 分支。
"""

from __future__ import annotations

import logging
from typing import Final

from . import spi

logger = logging.getLogger("hardening.attach")

#: mock 包名 -> 观测点名的映射。新增 mock 后端时在这里加一行。
_MOCK_PROVIDER_MAP: Final[dict[str, tuple[str, str]]] = {
    # (模块路径, 观测点名)
    "mock_mooncake.contract": ("kv_contract", "mock_mooncake.contract"),
    "mock_hcom.ledger": ("comm_ledger", "mock_hcom.ledger"),
    "mock_torch_npu.npu_runtime": ("runtime_pool", "mock_torch_npu.npu_runtime"),
    "mock_torch_npu.p4_ops": ("offload_hook", "mock_torch_npu.p4_ops"),
    # engine_probe 指向 mock 的「加严挂点槽位表」而非 fake_engine 本身：
    # 加严层要把查询函数塞进 mock 时，走这个通用槽位表（mock_hooks）。
    "mock_hooks": ("engine_probe", "mock_hooks"),
}


def attach_mock() -> bool:
    """探测并注册 mock 运行时的观测点。

    Returns:
        True 表示至少挂上了 `kv_contract`（核心观测点）；False 表示周围没有 mock
        或 mock 不完整，调用方应准备好接收 NA 判定。

    Note:
        单个观测点导入失败不影响其他观测点 —— 例如 mock 装了但没有 HCCL 记账，
        此时 `comm_ledger` 缺位、其余照挂。缺失项会由 :func:`spi.describe` 反映。
    """
    import importlib

    registered: dict[str, object] = {}
    for module_path, (provider_name, _label) in _MOCK_PROVIDER_MAP.items():
        try:
            module = importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001 — 缺任何单个模块都不该阻断挂接
            logger.debug("attach: 跳过 %s（%s）", module_path, exc)
            continue
        registered[provider_name] = module

    if not registered:
        logger.info("attach: 未发现 mock 运行时，加严层以降级模式运行")
        return False

    spi.register(**registered)

    core = "kv_contract" in registered
    logger.info(
        "attach: 已挂接 mock 观测点 %s%s",
        sorted(registered),
        "" if core else "（缺 kv_contract，KV 类校验将记 NA）",
    )
    return core


def attach_providers(**providers: object) -> dict[str, object]:
    """直接注册自定义观测点（真机插桩或自研 mock 后端用）。

    Example:
        真机上若能用 profiling 接口拿到运行时对象池计数：

        >>> attach_providers(runtime_pool=my_profiling_adapter)  # doctest: +SKIP
    """
    return spi.register(**providers)


__all__ = ["attach_mock", "attach_providers"]
