"""阶段 8 / I1：故障注入**框架**（`mock_inject.faults`）契约测试。

设计依据 `docs/35` §8c.1「故障注入的通用契约（三层共用）」五条：

| # | 契约 | 本文件的用例 |
|---|---|---|
| 1 | 默认关闭（不设 env ⟹ 行为与无故障完全一致） | `test_contract1_default_off_*` |
| 2 | 环境变量触发，命名 `MOCK_INJECT_<故障名>` | `test_contract2_env_naming` |
| 3 | 可重复（`_AT_CALL=N` 精确复现，且**只注入一次**） | `test_contract3_at_call_fires_once` |
| 4 | 只模拟硬件层表现（框架不替业务做重试/重连决策） | `test_contract4_no_software_decision` |
| 5 | 可定位（注入打日志） | `test_contract5_logs_capture` |

★为什么本文件是**真契约测试**而非"拿 mock 验 mock"：
被测对象 `faults.py` **本身没有真源码对应物**（真 910B 不提供故障注入 env）——
它是 mock 的**测试基础设施**。此类对象的验证标准与"mock 是否贴合 vllm 契约"
不同：要验的是**它自己的契约是否被遵守**（默认关闭 / 精确一次 / 确定性），
且**必须验"未开注入时零污染"**（契约 1 是它的存在理由）。
∴ 本文件的判据全部是**行为契约**，不涉及真源码对照（那是 FI-L1/L2/L3 注入点
测试的职责，那些注入点必须对照真契约）。

★独立性：本文件只 import `mock_inject.faults`，**不调 `mock_bootstrap.install()`**
（避免其全进程副作用污染别文件）；env 用 `monkeypatch` 逐用例清理。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 让 `mock_inject` 可导入（与本目录其他测试同口径）
from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
if str(_PKGS) not in sys.path:
    sys.path.insert(0, str(_PKGS))

from mock_inject import faults  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    """每个用例前清空注入计数 + 清掉所有 `MOCK_INJECT_*`（防跨用例泄漏）。"""
    faults.reset()
    for k in list(os.environ):
        if k.startswith("MOCK_INJECT_"):
            monkeypatch.delenv(k, raising=False)
    yield
    faults.reset()


# ============================================================
# 契约 1：默认关闭（不设 env ⟹ 与无故障完全一致）
# ============================================================

def test_contract1_default_off_should_inject() -> None:
    """未设任何 `MOCK_INJECT_*` ⟹ `should_inject` 恒 False。"""
    assert faults.should_inject("rdma_fail") is False


def test_contract1_default_off_tick_and_rate() -> None:
    """未设 env 时 `tick`/`rate_hit` 恒 False，**且不递增计数**。

    ★为什么"不递增"是契约的一部分：若未开注入也把计数器跑掉，那么
    "先跑 N 次正常请求、再设 `_AT_CALL=1` 开注入"会**命中不到**——
    故障无法精确复现（违反契约 3）。
    """
    for i in range(5):
        assert faults.tick("rdma_fail") is False
        assert faults.rate_hit("rdma_fail") is False
    # 计数未被动过：此刻开 AT_CALL=1 应立刻在下一次命中
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "1"
    assert faults.tick("rdma_fail") is True, (
        "未开注入期间的调用不应消耗计数（否则 _AT_CALL 无法精确复现）"
    )


def test_contract1_default_off_no_behavior_change() -> None:
    """`install()` 在无注入时**不改任何行为**（只回显"无注入"）。

    ★判据：install() 不得新增/修改任何 `MOCK_INJECT_*` env，也不得 raise。
    """
    before = {k: v for k, v in os.environ.items() if k.startswith("MOCK_INJECT_")}
    faults.install()  # 不得抛异常
    after = {k: v for k, v in os.environ.items() if k.startswith("MOCK_INJECT_")}
    assert before == after, "install() 不得改动注入相关 env"
    assert faults.active_faults() == {}


# ============================================================
# 契约 2：env 触发 + 命名规范
# ============================================================

def test_contract2_env_naming() -> None:
    """命名 `MOCK_INJECT_<故障名>`（全大写），大小写不敏感地查。"""
    os.environ["MOCK_INJECT_RDMA_FAIL"] = "1"
    assert faults.should_inject("rdma_fail") is True
    assert faults.should_inject("RDMA_FAIL") is True, "查名大小写不敏感"


def test_contract2_falsy_value_means_off() -> None:
    """显式 `0`/`false` 视为关闭（便于一份 env 文件里逐项开关）。"""
    for falsy in ("0", "false", "no", "off", ""):
        if falsy:
            os.environ["MOCK_INJECT_HCCL_TIMEOUT"] = falsy
        else:
            os.environ["MOCK_INJECT_HCCL_TIMEOUT"] = ""
        assert faults.should_inject("hccl_timeout") is False, f"{falsy!r} 应视为关闭"


def test_contract2_active_faults_echo() -> None:
    """`active_faults()` 回显生效项（诊断用，部署时核对 env 是否正确传达）。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_RATE"] = "0.1"
    os.environ["MOCK_INJECT_HCCL_TIMEOUT_SEC"] = "30"
    got = faults.active_faults()
    assert got == {
        "MOCK_INJECT_RDMA_FAIL_RATE": "0.1",
        "MOCK_INJECT_HCCL_TIMEOUT_SEC": "30",
    }


# ============================================================
# 契约 3：可重复（精确复现）
# ============================================================

def test_contract3_at_call_fires_once() -> None:
    """`_AT_CALL=3` ⟹ **只在第 3 次**命中，之后不再命中（精确一次）。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "3"
    hits = [i for i in range(1, 9) if faults.tick("rdma_fail")]
    assert hits == [3], f"应只在第 3 次命中且仅一次，实得 {hits}"


def test_contract3_at_call_defaults_to_first() -> None:
    """只设大开关（不设 `_AT_CALL`）⟹ 视为第 1 次命中。"""
    os.environ["MOCK_INJECT_MOONCAKE_DISCONNECT"] = "1"
    assert faults.tick("mooncake_disconnect") is True
    assert faults.tick("mooncake_disconnect") is False, "无 AT_CALL 时默认只命中一次"


def test_contract3_rate_is_deterministic() -> None:
    """`_RATE=0.1` ⟹ 确定性轮转（周期 10），**不用 `random`**。

    ★为什么要求确定性：故障注入要**可复现**（契约 3 精神）。用 `random` 的话
    同一个测试可能偶发通过/失败。
    """
    os.environ["MOCK_INJECT_Y_RATE"] = "0.1"
    hits = [i for i in range(1, 22) if faults.rate_hit("y")]
    assert hits == [1, 11, 21], f"周期 10 应命中 1/11/21，实得 {hits}"
    # 再跑一遍必须完全一致（确定性）
    faults.reset()
    again = [i for i in range(1, 22) if faults.rate_hit("y")]
    assert again == hits, "同 env 下两次运行必须一致（确定性）"


def test_contract3_rate_full_and_zero() -> None:
    """边界：`_RATE=1` 次次命中；`_RATE=0` 从不命中。"""
    os.environ["MOCK_INJECT_A_RATE"] = "1"
    assert all(faults.rate_hit("a") for _ in range(3))
    os.environ["MOCK_INJECT_B_RATE"] = "0"
    assert not any(faults.rate_hit("b") for _ in range(3))


def test_contract3_bad_value_ignored() -> None:
    """非法值（非整数/非数值）**不注入**（不 raise），并打印提示。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "abc"
    assert faults.tick("rdma_fail") is False
    os.environ["MOCK_INJECT_C_RATE"] = "xyz"
    assert faults.rate_hit("c") is False


# ============================================================
# 契约 4：只模拟硬件层表现（框架不替业务做决策）
# ============================================================

def test_contract4_no_software_decision() -> None:
    """框架**只回答"这次要不要注入"**，不持有重试/重连/降级策略。

    ★判据：`faults` 模块不得存在 retry/reconnect/fallback 类 API
    （**不替** vllm 做决策 —— 决策由业务代码自己跑；★2026-09-30 修正："不替它做"
    ≠ "不验它"，vllm 决策逻辑**是校验对象** —— 对齐 memory
    `mock_910b_hardware_not_software_behavior`）。
    """
    public = {n for n in dir(faults) if not n.startswith("_")}
    forbidden = {"retry", "reconnect", "fallback", "recover", "degrade"}
    leaked = public & forbidden
    assert not leaked, f"框架不得内建软件层决策：{leaked}"


def test_contract4_returns_only_verdict() -> None:
    """注入点是"返回硬件错误码"，框架只给"要不要注入"的判定，不给错误码本身。

    （错误码由注入点自己按真硬件语义提供，如 `swap_blocks_batch` 返 -1。）
    """
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "1"
    verdict = faults.tick("rdma_fail")
    assert verdict is True, "只回答布尔判定"
    assert isinstance(verdict, bool), "不得返回错误码/异常对象"


# ============================================================
# 契约 5：可定位（日志）
# ============================================================

def test_contract5_logs_capture(capsys: pytest.CaptureFixture[str]) -> None:
    """命中时打印"第 N 次调用 X 注入 Y 故障"，便于与上层异常分支对照。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "2"
    faults.tick("rdma_fail")  # 第 1 次：不命中，无日志
    faults.tick("rdma_fail")  # 第 2 次：命中
    out = capsys.readouterr().out
    assert "[mock_inject]" in out, "必须带统一前缀（便于 grep）"
    assert "第 2 次" in out, "必须标明是第几次调用"
    assert "RDMA_FAIL" in out, "必须标明故障名"


def test_contract5_install_echoes_active(capsys: pytest.CaptureFixture[str]) -> None:
    """`install()` 回显生效项（部署时一眼确认 env 是否传进来）。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_RATE"] = "0.1"
    faults.install()
    out = capsys.readouterr().out
    assert "MOCK_INJECT_RDMA_FAIL_RATE=0.1" in out


def test_contract5_log_injected_detail(capsys: pytest.CaptureFixture[str]) -> None:
    """注入点可用 `log_injected(name, detail)` 打印现场细节。"""
    faults.log_injected("rdma_fail", "swap_blocks_batch 第 3 个 block 目标地址错位")
    out = capsys.readouterr().out
    assert "rdma_fail" in out and "错位" in out