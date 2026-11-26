"""阶段 8 / H7：CV6 **异常恢复一致性**校验器（CP51~CP57 恢复后账本配平）。

设计依据 doc 29 SR21（"故障注入后 mock 的异常恢复能力"）+ doc 35 §8d
「FI 的验收：注入 ⟹ 恢复 ⟹ 账本必须重新自洽」。

## CV6 解决什么（★一句话）

**恢复"成功"的判据不是"没抛异常"，而是"账本重新配平"**。

注入故障（CP51~CP57）后，上层 vllm 的恢复代码（retry / reconnect / 重分配）
**自己跑**（mock 不替它决定，§8c.1 契约 4）。若恢复代码在重试时**重复记账**
或**漏记释放**，业务**照样跑通**（现象级正确），但账本已不自洽 ⟹ 批量运行时
资源缓慢泄漏 / 水位虚高。CV6 把"恢复"从"没报错"提升到"账本可配平"。

## 判据（四条，全取 mock 各层**独立记账**，不读 vllm 状态）

| 判据 | 等式 | 故障来源 |
|---|---|---|
| 1 传输 | `成功 + 失败 == 尝试` | CP51/CP53 |
| 2 句柄池 | `释放 + 活跃 == 创建` | CP57 |
| 3 HCCL 组 | `create - destroy == balance` | CP52 |
| 4 内存 | `已记账字节 == 成功分配之和` | CP46-48 |

★**为什么判据取"独立记账"**：等式两边都来自 mock 的记账面
（`fake_engine` / `FakeEvent._live` / `HcclGroupLedger` / `memory_watermark`），
校验器只做**配平核算**、不构造任何数字 ⟹ 不是"拿 mock 验 mock 自身"。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
if str(_PKGS) not in sys.path:
    sys.path.insert(0, str(_PKGS))

from mock_inject import faults  # noqa: E402
from hardening import (  # noqa: E402
    ValidationError,
    cv6_recovery,
    cv6_snapshot_from_mocks,
    install,
    reset_violations,
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    install()
    faults.reset()
    reset_violations()
    for k in list(os.environ):
        if k.startswith("MOCK_INJECT_"):
            monkeypatch.delenv(k, raising=False)
    yield
    faults.reset()


# ============================================================
# 判据 1：传输（CP51/CP53 恢复后）
# ============================================================

def test_cv6_transfer_ledger_balanced() -> None:
    """契约 1：尝试 5 / 成功 4 / 失败 1 ⟹ 配平（4+1==5），不报。"""
    assert cv6_recovery({"attempted_transfers": 5, "succeeded_transfers": 4,
                         "failed_transfers": 1}) is True


def test_cv6_transfer_ledger_unbalanced_raises() -> None:
    """★恢复代码把失败传输**漏记或重复计** ⟹ 账不平 ⟹ CV6 必报。"""
    with pytest.raises(ValidationError, match="CV6.*传输账不平"):
        cv6_recovery({"attempted_transfers": 5, "succeeded_transfers": 5,
                      "failed_transfers": 1})


def test_cv6_failed_exceeds_attempted_raises() -> None:
    """失败 > 尝试（重复计数）⟹ 必报。"""
    with pytest.raises(ValidationError, match="CV6.*重复计数"):
        cv6_recovery({"attempted_transfers": 2, "failed_transfers": 5})


# ============================================================
# 判据 2：句柄池（CP57 恢复后）
# ============================================================

def test_cv6_pool_balanced() -> None:
    """契约 1：建 10 / 释 10 / 活跃 0 ⟹ 配平。"""
    assert cv6_recovery({"pool_created": 10, "pool_released": 10,
                         "pool_live": 0}) is True


def test_cv6_pool_leak_raises() -> None:
    """★CP57 恢复后句柄泄漏（释放+活跃 != 创建）⟹ CV6 必报。"""
    with pytest.raises(ValidationError, match="CV6.*句柄账不平"):
        cv6_recovery({"pool_created": 10, "pool_released": 8, "pool_live": 1})


def test_cv6_pool_created_lt_live_raises() -> None:
    """创建计数丢失（已建 < 活跃）⟹ 必报。"""
    with pytest.raises(ValidationError, match="CV6.*创建计数丢失"):
        cv6_recovery({"pool_created": 3, "pool_live": 5})


# ============================================================
# 判据 3：HCCL 组（CP52 恢复后）
# ============================================================

def test_cv6_hccl_balanced() -> None:
    """契约 1：create 8 / destroy 8 / balance 0（sleep 后）⟹ 配平。"""
    assert cv6_recovery({"hccl_create": 8, "hccl_destroy": 8,
                         "hccl_balance": 0}) is True


def test_cv6_hccl_unrecovered_raises() -> None:
    """★CP52 超时后组未复原（create-destroy != balance）⟹ CV6 必报。"""
    with pytest.raises(ValidationError, match="CV6.*HCCL 组账不平"):
        cv6_recovery({"hccl_create": 8, "hccl_destroy": 7, "hccl_balance": 3})


def test_cv6_hccl_over_destroy_raises() -> None:
    """超销毁（destroy > create）⟹ 必报。"""
    with pytest.raises(ValidationError, match="CV6.*超销毁"):
        cv6_recovery({"hccl_create": 3, "hccl_destroy": 5, "hccl_balance": 0})


# ============================================================
# 判据 4：内存（CP46-48 恢复后）
# ============================================================

def test_cv6_mem_balanced() -> None:
    """契约 1：已记账 == 成功分配之和 ⟹ 配平。"""
    assert cv6_recovery({"alloc_booked_bytes": 4096,
                         "alloc_succeeded_bytes": 4096}) is True


def test_cv6_mem_failed_alloc_booked_raises() -> None:
    """★CP46-48：OOM 失败的分配被**误入账** ⟹ 水位虚高 ⟹ CV6 必报。"""
    with pytest.raises(ValidationError, match="CV6.*内存账不平"):
        cv6_recovery({"alloc_booked_bytes": 8192, "alloc_succeeded_bytes": 4096})


# ============================================================
# 契约 1：空快照 / 缺字段不误报
# ============================================================

def test_cv6_empty_snapshot_no_violation() -> None:
    """空快照 ⟹ 无判据 ⟹ 不报（不猜）。"""
    assert cv6_recovery({}) is True
    assert cv6_recovery(None) is True


def test_cv6_partial_keys_skip_missing_judgments() -> None:
    """只给了部分键 ⟹ 只判能给判的，缺的跳过（不误报）。"""
    assert cv6_recovery({"hccl_create": 4, "hccl_balance": 4}) is True, \
        "缺 hccl_destroy ⟹ 只判 create>=balance"


# ============================================================
# ★端到端：真注入 ⟹ 真恢复 ⟹ CV6 从真记账取快照判配平
# ============================================================

def test_cv6_snapshot_from_mocks_real_recovery() -> None:
    """★综合：CP51 注入 1 笔失败 ⟹ 真引擎记账 ⟹ CV6 从快照判配平。

    ★为什么这是真契约测试：快照取自 `MockTransferEngine` 的**真记账面**
    （`transfer_log` + `_fault_injected_count`），CV6 只核算 ⟹ 不是自证。
    """
    from mock_mooncake import fake_engine as fe

    me = fe.MockTransferEngine()
    me.register_memory(0x1000_0000, 0x10000, stride=0x1000, block_len=0x1000,
                       obj=bytearray(0x10000))
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "2"
    # 3 笔：第 1 笔成功、第 2 笔失败（-1）、第 3 笔成功 ⟹ 尝试 3 / 失败 1 / 成功 2
    r1 = me.batch_transfer_sync_read("s", [0x1000_0000], [0x1000_0000], [0x1000])
    r2 = me.batch_transfer_sync_read("s", [0x1000_0000], [0x1000_0000], [0x1000])
    r3 = me.batch_transfer_sync_read("s", [0x1000_0000], [0x1000_0000], [0x1000])
    assert (r1, r2, r3) == (0, -1, 0), f"注入应只命中第 2 笔，实得 {(r1, r2, r3)}"

    snap = cv6_snapshot_from_mocks(me)
    assert snap["attempted_transfers"] == 3
    assert snap["failed_transfers"] == 1
    assert snap["succeeded_transfers"] == 2
    # ★独立性核验（验证代理 2026-09-22 指出的可证伪性）：
    #   成功笔数必须来自引擎的**独立真实计数器** `_success_count`，**不是**
    #   由 `attempted - failed` 反推 —— 否则下面的等式恒真（同义反复）。
    assert snap["succeeded_transfers"] == me._success_count == 2, \
        "succeeded 必须取自引擎独立计数器，而非反推"
    # ★恢复后账本必须配平（成功 2 + 失败 1 == 尝试 3）
    assert cv6_recovery(snap) is True


def test_cv6_snapshot_equation_is_falsifiable() -> None:
    """★可证伪性：篡改引擎的独立成功计数 ⟹ 等式**必须**破裂（CV6 报错）。

    ★为什么必须有这条（验证代理 2026-09-22 发现原用例的等式是同义反复）：
    若 `succeeded` 由 `attempted - failed` 反推，则等式**恒真**，永不可能失败。
    本用例人为制造"成功计数与尝试不符"（模拟恢复代码漏记/重复记账），
    断言 CV6 **确实 raise** ⟹ 证明该等式是真判据而非同义反复。
    """
    from mock_mooncake import fake_engine as fe

    me = fe.MockTransferEngine()
    me.register_memory(0x1000_0000, 0x10000, stride=0x1000, block_len=0x1000,
                       obj=bytearray(0x10000))
    # 2 笔成功、0 失败 ⟹ 正常应配平（2 == 2）
    me.batch_transfer_sync_read("s", [0x1000_0000], [0x1000_0000], [0x1000])
    me.batch_transfer_sync_read("s", [0x1000_0000], [0x1000_0000], [0x1000])
    snap = cv6_snapshot_from_mocks(me)
    assert snap["succeeded_transfers"] == 2
    assert cv6_recovery(snap) is True
    # ★人为破坏独立成功计数（模拟"恢复代码漏记一笔成功"）⟹ 等式破裂
    me._success_count = 1
    bad = cv6_snapshot_from_mocks(me)
    assert bad["succeeded_transfers"] == 1, "应从独立计数器读到被破坏的值"
    with pytest.raises(ValidationError, match="CV6.*传输账不平"):
        cv6_recovery(bad)


def test_cv6_snapshot_pool_balanced_after_clean_use() -> None:
    """★综合：建 event/stream ⟹ 释放 ⟹ CV6 从 mock 真账本判池配平。"""
    from mock_torch_npu import npu_runtime as rt

    rt.FakeEvent._live.clear()
    rt.FakeStream._live.clear()
    evs = [rt.FakeEvent() for _ in range(4)]
    ss = [rt.FakeStream() for _ in range(3)]
    live_before = len(rt.FakeEvent._live) + len(rt.FakeStream._live)
    assert live_before == 7
    # 显式释放（模拟业务用完归还）
    for e in evs:
        rt.FakeEvent._live.discard(e._handle)
    for s in ss:
        rt.FakeStream._live.discard(s._handle)
    snap = cv6_snapshot_from_mocks(None)
    assert snap["pool_live"] == 0
    assert cv6_recovery(snap) is True


def test_cv6_disabled_lets_unbalanced_slip(monkeypatch) -> None:
    """★反证：关掉校验器 ⟹ 不平的账**静默通过**（证明 raise 来自 CV6）。"""
    import hardening as mv

    monkeypatch.setattr(mv, "_ENABLED", False)
    bad = {"attempted_transfers": 2, "succeeded_transfers": 2,
           "failed_transfers": 1}
    assert mv.cv6_recovery(bad) is True, "关掉校验器后不平的账应静默通过"