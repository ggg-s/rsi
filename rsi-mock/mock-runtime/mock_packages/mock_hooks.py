"""mock 侧的加严扩展点（具名槽位）。

## 依赖方向：加严层 → mock

mock **不认识任何校验器**，只提供一批具名槽位。加严层启动时把自己的函数放进槽位，
mock 在关键路径上调用槽位里的函数。没有加严层时槽位为空，mock 行为与「无加严」完全一致。

## 为什么要有这一层

历史上 mock 侧写死了 ``from mock_validate import order_ok`` 这类导入。
后果是：加严层一改名 / 一拆分，导入失败被 ``except ImportError: pass`` 吞掉，
**校验静默失效** —— 所有不依赖「必须 raise」的测试仍然全绿，问题只在真跑时才暴露。

槽位化之后，这种失效模式在结构上就不存在了：mock 从不 import 加严层。

## 两类槽位

- **通知式** ``call(name, *args)``：逐个调用已注册的函数，**异常向上传播**
  （校验器靠抛 ``ValidationError`` 报违例，必须让它冒出来）。
- **查询式** ``get(name)``：取回单个函数，mock 用它向加严层要数据
  （如「本端 KV 结构声明是什么」）。返回 ``None`` 表示未注册。

## 槽位清单

| 槽位 | 类型 | 触发点 | 用途 |
|---|---|---|---|
| ``event_wait`` | 通知 | ``FakeEvent.wait`` | 事件依赖链时序（CV3） |
| ``wait_event`` | 通知 | ``FakeStream.wait_event`` | 同上 |
| ``cv7_local_structure`` | 查询 | ``fake_engine`` 传输现场 | 取本端 KV 结构声明 |
| ``cv7_remote_declaration`` | 查询 | ``fake_engine`` 传输现场 | 取对端声明（跨进程通道） |

新增槽位请同步更新本表与 ``hardening/attach.py``。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Final

logger = logging.getLogger("mock_hooks")

#: 合法的通知式槽位名
NOTIFY_SLOTS: Final[frozenset[str]] = frozenset({"event_wait", "wait_event"})

#: 合法的查询式槽位名
QUERY_SLOTS: Final[frozenset[str]] = frozenset(
    {"cv7_local_structure", "cv7_remote_declaration"}
)

_ALL_SLOTS: Final[frozenset[str]] = NOTIFY_SLOTS | QUERY_SLOTS

_notify: dict[str, list[Callable[..., Any]]] = {}
_query: dict[str, Callable[..., Any]] = {}


def _check(name: str) -> None:
    if name not in _ALL_SLOTS:
        raise ValueError(
            f"未知槽位 {name!r}；合法槽位：{sorted(_ALL_SLOTS)}"
        )


def register(name: str, fn: Callable[..., Any]) -> None:
    """注册槽位处理器。

    通知式槽位可注册多个（按注册顺序调用）；查询式槽位后注册的覆盖先注册的。
    """
    _check(name)
    if name in NOTIFY_SLOTS:
        if fn not in _notify.setdefault(name, []):
            _notify[name].append(fn)
    else:
        _query[name] = fn
    logger.debug("mock_hooks: 注册 %s -> %r", name, fn)


def unregister(name: str, fn: Callable[..., Any] | None = None) -> bool:
    """注销。查询式槽位忽略 ``fn``，直接清空。"""
    _check(name)
    if name in NOTIFY_SLOTS:
        hooks = _notify.get(name, [])
        if fn is None:
            had = bool(hooks)
            hooks.clear()
            return had
        if fn in hooks:
            hooks.remove(fn)
            return True
        return False
    return _query.pop(name, None) is not None


def call(name: str, *args: Any, **kwargs: Any) -> None:
    """通知式：逐个调用已注册处理器。

    **不捕获异常** —— 校验器靠抛异常报告违例，吞掉就等于静默放行。
    """
    for fn in list(_notify.get(name, ())):
        fn(*args, **kwargs)


def get(name: str) -> Callable[..., Any] | None:
    """查询式：取回处理器；未注册返回 ``None``。"""
    _check(name)
    return _query.get(name)


def status() -> dict[str, bool]:
    """各槽位是否已填充。用于启动日志与自检。"""
    out: dict[str, bool] = {}
    for name in sorted(NOTIFY_SLOTS):
        out[name] = bool(_notify.get(name))
    for name in sorted(QUERY_SLOTS):
        out[name] = _query.get(name) is not None
    return out


def reset() -> None:
    """清空全部槽位。测试用。"""
    _notify.clear()
    _query.clear()


__all__ = [
    "NOTIFY_SLOTS",
    "QUERY_SLOTS",
    "register",
    "unregister",
    "call",
    "get",
    "status",
    "reset",
]
