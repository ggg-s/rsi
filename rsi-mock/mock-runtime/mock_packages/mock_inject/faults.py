"""I1：故障注入**框架**（env 驱动 + 命名/计数/日志契约）。

依据 `docs/35` §8c.1「故障注入的通用契约（三层共用）」五条：

1. **默认关闭** —— 不设环境变量时行为与无故障**完全一致**（不污染正常测试）
2. **环境变量触发** —— 命名对齐 SR7.5 风格 ``MOCK_INJECT_<故障名>``
3. **可重复** —— 支持"第 N 次调用注入"（``MOCK_INJECT_<故障名>_AT_CALL=N``），
   保证故障精确复现
4. **只模拟硬件层表现** —— mock 只返回**硬件会返回的**错误/状态（失败码/超时/
   断线状态）；**不替** vllm 做软件层的重试/重连/降级决策
   （对齐 memory ``mock_910b_hardware_not_software_behavior``）。
   ★2026-09-30 修正：本条禁的是"**替它做**"，不是"**不验它**"——vllm 的恢复/换出
   决策逻辑**是校验对象**（`UR1.11` 三条件交集者），如 SR18 CV6 校验"恢复后状态干净"
5. **可定位** —— 注入点打印"第 N 次调用 X 注入 Y 故障"日志，便于与上层异常
   分支对照

## ★为什么本模块独立于 `hardening` 的注入标志

阶段 5 在 `hardening` 里预留了 ``_INJECTIONS`` 集合 + ``enable_injection`` /
``injection_enabled`` 三个 API（设计意图："阶段 8 的注入器只需调用它，**无需改
校验器一行**"）。本模块正是那个"阶段 8 注入器"——它把 **env 契约**翻译成对
``hardening`` 标志位的**置位/复位**，并提供**调用计数**语义（阶段 5 未做）。

职责划分（勿混）：
- ``hardening``：**校验**传输是否符合契约（CV1-CV6），并持有注入**标志位**
- ``mock_inject.faults``（本模块）：**解析 env** ⟹ **驱动标志位** ⟹ 供**注入点**
  查询"这次调用要不要注入、注入什么"

## ★三种查询形态（注入点按需选用）

- :func:`should_inject` —— 二态启用（配合 ``hardening.injection_enabled``）
- :func:`tick` —— **调用计数**版：命中 ``_AT_CALL=N`` 时返回 True（**只命中一次**）
- :func:`rate_hit` —— **概率**版：``_RATE=p`` 每次按 p 命中

★三种都遵守契约 1：**未设对应 env 时恒返 False**，调用方无需自己判 env。
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

# 本模块的日志前缀（契约 5：可定位）。用 print 而非 logging ——
# 注入点在 vllm 子进程里被调用，logging 配置未必就位；print 到 stdout 一定能看到
# （对齐 sitecustomize 里 F13 的教训：不要依赖第三方 logging 配置）。
_LOG_PREFIX = "[mock_inject]"

# 已注入次数计数（按"故障名"分桶）。`_AT_CALL=N` 靠它判"第 N 次调用"。
_CALL_COUNT: dict[str, int] = defaultdict(int)

# 已经命中过 `_AT_CALL` 的故障名 —— 保证"第 N 次"**只注入一次**
# （若不记，N 之后每次调用都会命中，与"精确复现一次故障"的意图不符）。
_FIRED: set[str] = set()


def _env(name: str) -> str | None:
    """读一个注入项的环境变量（``None``/空串 均视为未设）。

    ★入参统一 ``upper()`` —— 故障名在调用侧习惯小写（``"rdma_fail"``），
    而 env 键按 §8c.1 规范是全大写（``MOCK_INJECT_RDMA_FAIL``）。归一在
    本函数内做，免得每个调用方各写一遍 ``.upper()`` 而漏掉某处。
    """
    val = os.environ.get(f"MOCK_INJECT_{name.upper()}")
    return val if val not in (None, "") else None


def _truthy(val: str) -> bool:
    """```"1"/"true"/"yes"/"on"``（忽略大小写）为真；其余为假。"""
    return val.strip().lower() in ("1", "true", "yes", "on")


def should_inject(name: str) -> bool:
    """二态查询：``MOCK_INJECT_<name>`` 为真值 ⟹ True。

    ★契约 1：未设该 env 时**恒返 False**（调用方不必自己判 env）。

    Args:
        name: 故障名（如 ``"rdma_fail"`` / ``"hccl_timeout"`` /
            ``"mooncake_disconnect"`` / ``"event_early"``）。

    Returns:
        是否启用该注入点。
    """
    val = _env(name)
    if val is None:
        return False
    # `_AT_CALL` / `_RATE` 是**修饰后缀**，本体出现即代表启用
    # （具体哪一次命中由 tick/rate_hit 决定）。这里只判"大开关"。
    # ★值为 "0"/"false" 视为**显式关闭**（便于同一 env 文件里逐项开关）。
    return _truthy(val)


def tick(name: str, *, at_call: int | None = None) -> bool:
    """**调用计数**版：第 N 次调用时命中（且**只命中一次**）。

    用法（注入点侧）::

        if faults.tick("rdma_fail"):        # 读 env 里的 _AT_CALL
            return -1                        # 只模拟"硬件返回失败码"

    Args:
        name: 故障名。
        at_call: 显式指定"第几次"；``None`` ⟹ 从
            ``MOCK_INJECT_<NAME>_AT_CALL`` 读。

    Returns:
        True 表示**本次调用**应注入。

    ★契约 1：未设对应 env（且未显式传 ``at_call``）时，**不递增计数**，
    恒返 False —— 避免"没开注入却把计数器跑掉"导致后续开注入时偏移。
    """
    if at_call is None:
        raw = _env(f"{name.upper()}_AT_CALL")
        if raw is None:
            # 也允许"只设大开关、不设 AT_CALL" ⟹ 视为第 1 次
            if _env(name.upper()) is None:
                return False  # 契约 1：完全没开
            at_call = 1
        else:
            try:
                at_call = int(raw)
            except ValueError:
                _log(f"MOCK_INJECT_{name.upper()}_AT_CALL={raw!r} 非整数，忽略本次注入")
                return False

    key = name.upper()
    _CALL_COUNT[key] += 1
    nth = _CALL_COUNT[key]
    if nth == at_call and key not in _FIRED:
        _FIRED.add(key)
        _log(f"第 {nth} 次调用 {key} 注入故障（AT_CALL={at_call}）")
        return True
    return False


def rate_hit(name: str, rate: float | None = None) -> bool:
    """**概率**版：``MOCK_INJECT_<NAME>_RATE=p`` ⟹ 每次按 p 命中。

    ★用确定性伪随机（按调用序号轮转），**不用** `random` —— 故障注入要
    **可复现**（契约 3 的精神）。p=0.1 表示"每 10 次命中 1 次"。

    Args:
        name: 故障名。
        rate: 命中率（0~1）；``None`` ⟹ 从 env 读。

    Returns:
        本次调用是否命中。
    """
    key = name.upper()
    if rate is None:
        raw = _env(f"{key}_RATE")
        if raw is None:
            if _env(key) is None:
                return False  # 契约 1
            return False  # 设了大开关但没给 rate ⟹ 交给 tick/should_inject
        try:
            rate = float(raw)
        except ValueError:
            _log(f"MOCK_INJECT_{key}_RATE={raw!r} 非数值，忽略")
            return False

    _CALL_COUNT[f"{key}#rate"] += 1
    nth = _CALL_COUNT[f"{key}#rate"]
    if rate <= 0:
        return False
    if rate >= 1:
        _log(f"第 {nth} 次调用 {key} 按 RATE={rate} 注入故障")
        return True
    # 确定性轮转：每 1/rate 次命中一次（第 1 次即命中，便于测试）
    period = max(1, round(1.0 / rate))
    hit = ((nth - 1) % period) == 0
    if hit:
        _log(f"第 {nth} 次调用 {key} 按 RATE={rate}（周期 {period}）注入故障")
    return hit


def _log(msg: str) -> None:
    """契约 5：注入点日志（可定位）。"""
    print(f"{_LOG_PREFIX} {msg}", flush=True)


def log_injected(name: str, detail: str = "") -> None:
    """供**注入点自身**打印"注入了什么"（比 tick/rate_hit 更细的现场信息）。

    Args:
        name: 故障名。
        detail: 现场细节（如 ``"swap_blocks_batch 第 3 个 block 目标地址错位 1"``）。
    """
    suffix = f"：{detail}" if detail else ""
    _log(f"注入 {name}{suffix}")


def reset() -> None:
    """清空计数与"已命中"记录（**测试用**；正常运行不需调用）。

    ★为什么不自动在 ``install()`` 里清：注入计数是**进程级运行态**，
    一个进程跑一次故障序列；测试之间需要隔离，故显式提供。
    """
    _CALL_COUNT.clear()
    _FIRED.clear()


def active_faults() -> dict[str, Any]:
    """回显当前生效的注入项（**诊断用**，供部署脚本/测试核对 env 是否正确传达）。

    Returns:
        形如 ``{"MOCK_INJECT_RDMA_FAIL_RATE": "0.1", ...}`` 的字典
        （只含以 ``MOCK_INJECT_`` 开头且非空的项）。
    """
    return {
        k: v
        for k, v in os.environ.items()
        if k.startswith("MOCK_INJECT_") and v
    }


def install() -> None:
    """挂载注入框架（幂等）。

    ★本函数**不装任何注入点** —— 注入点由各层实现（FI-L1/L2/L3）自己调用
    :func:`should_inject` / :func:`tick` / :func:`rate_hit` 查询。
    这里只负责**回显当前 env**，让部署时能一眼确认"注入是否真的传进来了"
    （契约 5 的可定位性在**进程启动期**的体现）。

    ★契约 1 由此保证：未设 ``MOCK_INJECT_*`` 时本函数只打印"无注入"，
    **不改任何行为**。
    """
    faults = active_faults()
    if faults:
        for k, v in sorted(faults.items()):
            _log(f"生效：{k}={v}")
    else:
        _log("无故障注入（未设 MOCK_INJECT_*）")


__all__ = [
    "should_inject",
    "tick",
    "rate_hit",
    "log_injected",
    "reset",
    "active_faults",
    "install",
]