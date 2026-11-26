"""加严层的观测点抽象（Service Provider Interface）。

## 为什么需要这一层

加严校验器要做的事是「在不改变被测系统行为的前提下，旁路观测它的内部状态并判定正确性」。
观测对象可能是：

- **mock 运行时**（本项目的 910B mock，或将来扩展的 950 / NVIDIA / 平头哥 mock）
- **真实硬件上的真实实现**（NPU 真卡上的 vllm-ascend）

如果校验器直接 `from mock_mooncake import contract`，它就永久绑死在 mock 上，
真机场景完全用不了。所以校验器只依赖本模块定义的**五类观测点**，
具体由谁提供、提供多少，在运行时决定。

## 五类观测点

| 观测点 | 用途 | 典型提供者 | 真机是否可得 |
|---|---|---|---|
| `kv_contract` | KV 传输的内容/结构/顺序校验挂点 | mock_mooncake.contract | ⚠️ 需插桩，通常退化 |
| `comm_ledger` | 集合通信建/销/存量的记账 | mock_hcom.ledger | ✅ 可读 HCCL 自身统计 |
| `runtime_pool` | 事件/流等运行时对象池存活数 | mock_torch_npu.npu_runtime | ⚠️ 需 profiling 接口 |
| `offload_hook` | offload 换出决策的观测挂点 | mock_torch_npu.p4_ops | ⚠️ 需插桩 |
| `engine_probe` | KV 搬运现场（取源字节，内容校验用） | mock_mooncake.fake_engine | ⚠️ 需插桩 |

**能力缺失是正常状态。** 校验器必须能回答「我这个检查项在当前环境不可判定」，
而不是崩掉或静默放行 —— 见 `verdict.py` 的三态口径（PASS / FAIL / NA）。

## 用法

提供方（mock 或真机插桩）：

```python
from hardening import spi

spi.register(
    kv_contract=my_contract_module,
    comm_ledger=my_ledger_module,
)
```

使用方（校验器）：

```python
from hardening import spi

contract = spi.get("kv_contract")
if contract is None:
    return spi.na("kv_contract 未提供，KV 内容校验不可判定")
contract.install_content_validator(my_validator)
```

## 约定

- 注册幂等：同名重复注册会覆盖，并返回被覆盖的旧值。
- `get()` 永不抛异常，缺失返回 `None`。
- 提供者的接口是**鸭子类型**：只要求实现校验器实际用到的方法，
  缺失的方法由校验器侧 `getattr(x, 'name', None)` 自行判断。
"""

from __future__ import annotations

import logging
from typing import Any, Final

logger = logging.getLogger("hardening.spi")

#: 合法观测点名。新增观测点必须同时更新本表与 README 的能力矩阵。
PROVIDER_NAMES: Final[frozenset[str]] = frozenset(
    {
        "kv_contract",     # KV 传输校验挂点（install_content_validator / install_structure_validator / install_validators）
        "comm_ledger",     # 集合通信记账（get_ledger / snapshot / balance）
        "runtime_pool",    # 运行时对象池（FakeEvent._live / FakeStream._live 等）
        "offload_hook",    # offload 决策观测挂点（_offload_hook_installed / install_offload_hook）
        "engine_probe",    # KV 搬运现场（fake_engine 的 _do_move 观测，用于内容校验取源字节）
    }
)

_PROVIDERS: dict[str, Any] = {}
_MISSING_LOGGED: set[str] = set()


def register(**providers: Any) -> dict[str, Any]:
    """注册观测点提供者。

    Args:
        **providers: 观测点名 -> 提供者对象。名字必须在 :data:`PROVIDER_NAMES` 内。

    Returns:
        被覆盖的旧提供者（name -> old）。新注册的名字不会出现在返回值里。

    Raises:
        ValueError: 出现未知观测点名。这是编程错误，不静默忽略 ——
            否则拼错名字会让校验器以为「该能力未提供」而静默降级成 NA。
    """
    unknown = set(providers) - PROVIDER_NAMES
    if unknown:
        raise ValueError(
            f"未知观测点 {sorted(unknown)}；合法名字：{sorted(PROVIDER_NAMES)}"
        )

    replaced: dict[str, Any] = {}
    for name, provider in providers.items():
        if provider is None:
            # None 显式注销，等价于「本环境不提供该能力」
            if name in _PROVIDERS:
                replaced[name] = _PROVIDERS.pop(name)
            continue
        if name in _PROVIDERS:
            replaced[name] = _PROVIDERS[name]
        _PROVIDERS[name] = provider
        _MISSING_LOGGED.discard(name)

    if replaced:
        logger.debug("spi: 覆盖已注册的观测点 %s", sorted(replaced))
    if providers:
        logger.debug("spi: 注册观测点 %s", sorted(providers))
    return replaced


def get(name: str) -> Any | None:
    """取观测点提供者；未注册返回 `None`（不抛异常）。

    Args:
        name: 观测点名，必须属于 :data:`PROVIDER_NAMES`。

    Returns:
        提供者对象，或 `None`。
    """
    provider = _PROVIDERS.get(name)
    if provider is None and name not in _MISSING_LOGGED:
        # 每个观测点只提示一次，避免刷屏
        _MISSING_LOGGED.add(name)
        logger.info("spi: 观测点 %s 未提供（相关校验项将判定为 NA）", name)
    return provider


def require(name: str) -> Any:
    """取观测点提供者；未注册时抛 `LookupError`。

    仅在「该观测点缺失意味着调用方逻辑错误」时使用。校验器通常应用 :func:`get`
    并降级为 NA —— 因为真机上某些观测点天然不可得。
    """
    provider = get(name)
    if provider is None:
        raise LookupError(f"观测点 {name} 未注册")
    return provider


def available() -> dict[str, bool]:
    """当前各观测点是否可用。用于生成能力矩阵 / 写进判定报告。"""
    return {name: name in _PROVIDERS for name in sorted(PROVIDER_NAMES)}


def describe() -> str:
    """人类可读的观测点状态，方便排查「为什么某校验项是 NA」。"""
    lines = ["hardening.spi 观测点状态："]
    for name in sorted(PROVIDER_NAMES):
        provider = _PROVIDERS.get(name)
        if provider is None:
            lines.append(f"  {name:<14} ✗ 未提供")
        else:
            label = getattr(provider, "__name__", type(provider).__name__)
            lines.append(f"  {name:<14} ✓ {label}")
    return "\n".join(lines)


def reset() -> None:
    """清空所有注册与 NA 记账。测试用；生产路径不应调用。"""
    _PROVIDERS.clear()
    _MISSING_LOGGED.clear()
    _NA_NOTES.clear()


#: 「不可判定」的原因列表。与「真的通过」分开记，报告里才能区分。
_NA_NOTES: list[str] = []


def na(reason: str) -> bool:
    """把「不可判定」记成一条 NA 并返回 True（不打断调用方）。

    返回 True 是刻意的：上游校验器多数以布尔返回表示「未发现违例」，
    缺少观测点不该被判成 FAIL。但它也**不是 PASS** —— 原因会进 :func:`na_notes`，
    报告据此把该检查项标成 NA。

    Args:
        reason: 不可判定的原因，必须带上观测点名，便于定位是环境缺失还是逻辑问题。
    """
    if reason not in _NA_NOTES:
        _NA_NOTES.append(reason)
    logger.info("spi: NA — %s", reason)
    return True


def na_notes() -> list[str]:
    """取全部 NA 原因（去重、保序）。判定报告应据此标注不可判定项。"""
    return list(_NA_NOTES)


__all__ = [
    "PROVIDER_NAMES",
    "register",
    "get",
    "require",
    "available",
    "describe",
    "reset",
    "na",
    "na_notes",
]
