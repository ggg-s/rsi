"""阶段 8 / I4：FI-L3 **数据状态**故障注入（CP54 / CP55 / CP56）。

设计依据 `docs/35` §8c.4「FI-L3: 数据状态故障（★验证**校验器**的有效性）」：

| 检查点 | 故障 | 注入 env | ★期望：**哪个校验器**应报 |
|---|---|---|---|
| **CP54** | 时序倒置（事件提前完成） | `MOCK_INJECT_EVENT_EARLY[=_AT_CALL=N]` | **CV3** `order_ok`（`_injected_early` 标志） |
| **CP55** | 静默数据错位（目标地址不合法） | `MOCK_INJECT_SILENT_MISALIGN=1`（非块边界）/ `=OUT_OF_REGION`（越段） | **CV4b** `cv4_addressing`（判据 2 / 判据 1·3） |
| **CP56** | 部分写（只搬前半） | `MOCK_INJECT_PARTIAL_WRITE=1` | **CV1** `cv1_move`（短搬）+ **CV4b** |

★★**本文件的意图与其它 FI 文件不同**（关键，勿混）：
- FI-L1/L2（`test_stage8_fi_l1_comm.py` / `_l2_resource.py`）验的是"**注入后，
  真源码/业务**是否按自己的逻辑反应"。
- **FI-L3 验的是"**校验器**能否抓到**——注入一个**硬件会静默出错**的数据状态
  （错位 / 半搬 / 时序倒置），然后断言 **CV1/CV3/CV4b 自己 raise**。
  若校验器**抓不到**，即"校验器有洞"，必须记为真缺陷。

★★**为什么 CP55 的注入模型必须是"非块边界 / 越段"而非"相邻块"**（I4 实测修正）：
真契约（`mooncake_hybrid_connector.py:694-696`）里 `local_block_id`（源）与
`remote_block_id`（目标）是**两个独立变量**，按索引配对 ⟹ **块号本就允许不同**
（块 2 → 块 3 是合法搬移）。故"相邻块错位"在**地址形态上不可区分**于合法搬移，
任何校验器都**不该**据此报错（报即假阳性）。真机可判、且确会发生的"静默错位"
是**地址落到块网格之外**（stride/基址算错 ⟹ 非块边界；块号越界 ⟹ 越段）。

★**为什么 CP54 的"正常路径未 record 的 wait"不报**：真硬件上 wait 一个尚未
record 的事件是**合法阻塞等待**（非错误）⟹ 只有**注入置位 `_injected_early`**
时才判违例（阶段 5 已固化此语义，`hardening/__init__.py:670`）。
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
    get_violations,
    install,
    reset_violations,
)

_L0 = 0x1000_0000
_L1 = 0x2000_0000
_SEG = 0x10000      # 每段 64 KB
_STRIDE = 0x1000    # 每块 4 KB
_BLEN = 0x1000


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    """清注入计数 + 清 `MOCK_INJECT_*` + 清违例记账（防跨用例泄漏）。"""
    install()  # 装上真校验器（含 CV4b）
    faults.reset()
    reset_violations()
    for k in list(os.environ):
        if k.startswith("MOCK_INJECT_"):
            monkeypatch.delenv(k, raising=False)
    yield
    faults.reset()
    reset_violations()


@pytest.fixture
def eng():
    """干净的双层引擎（每层 64 KB / stride 4 KB / 声明 block_len）。"""
    from mock_mooncake import fake_engine as fe

    e = fe.MockTransferEngine()
    e.register_memory(_L0, _SEG, stride=_STRIDE, block_len=_BLEN,
                      obj=bytearray(_SEG))
    e.register_memory(_L1, _SEG, stride=_STRIDE, block_len=_BLEN,
                      obj=bytearray(_SEG))
    return e


# ============================================================
# CP55：静默数据错位 ⟹ CV4b 必须报
# ============================================================

def test_cp55_baseline_clean_transfer_passes(eng) -> None:
    """契约 1：未注入 ⟹ 合法同层搬移**零违例**（CV4b 不误报）。"""
    eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    assert get_violations() == [], "合法同层搬移不该被任何校验器报错"


def test_cp55_same_layer_block_remap_is_legal(eng) -> None:
    """★反"假阳性"：块 2 → 块 3（同层、都合法）**不该**报 —— 真契约允许。

    真源码 `:694-696` 的 local/remote block_id 是独立变量 ⟹ 块号不同 = 合法搬移。
    若此用例 FAIL（被报违例），说明校验器退回了"要求块号全等"的**假阳性**判据。
    """
    eng.batch_transfer_sync_read("s", [_L0 + 2 * _STRIDE], [_L0 + 3 * _STRIDE],
                                 [_BLEN])
    assert get_violations() == [], "同层块号重映射是合法搬移，不得报违例"


def test_cp55_nonboundary_misalign_caught_by_cv4b(eng) -> None:
    """★CP55（非块边界）：目标地址 +1 字节 ⟹ **CV4b 判据 2** 必须报。

    ★真机形态：stride / 层基址算错一位 ⟹ 地址不在块边界上 ⟹ 无对应块号。
    """
    os.environ["MOCK_INJECT_SILENT_MISALIGN"] = "1"
    with pytest.raises(ValidationError, match="CV4b.*非块边界"):
        eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    assert any(v["kind"] == "CV4b" for v in get_violations())


def test_cp55_out_of_region_caught_by_cv4b(eng) -> None:
    """★CP55（越段）：目标地址越出本段 ⟹ **CV4b 判据 1/3** 必须报。

    ★真机形态：块号越界（`k >= num_blocks`）⟹ 写到相邻段 ⟹ 踩别人的数据。
    """
    os.environ["MOCK_INJECT_SILENT_MISALIGN"] = "OUT_OF_REGION"
    with pytest.raises(ValidationError, match="CV4b.*超出第"):
        eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    assert any(v["kind"] == "CV4b" for v in get_violations())


def test_cp55_at_call_one_shot(eng) -> None:
    """CP55：`_AT_CALL` 形态只命中一次（对齐 §8c.1 契约 3"精确复现"）。"""
    os.environ["MOCK_INJECT_SILENT_MISALIGN_AT_CALL"] = "1"
    with pytest.raises(ValidationError):
        eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    # 第二次不该再注入（env 已被 tick 消费 ⟹ 不再命中）
    reset_violations()
    eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    assert get_violations() == [], "AT_CALL 只命中一次，第 2 次应恢复正常"


# ============================================================
# CP56：部分写 ⟹ CV1 必须报
# ============================================================

def test_cp56_partial_write_caught_by_cv1(eng) -> None:
    """★CP56：只搬前半（后半 length=0）⟹ **CV1** 必报短搬。

    ★真机形态：`swap_blocks_batch` 只处理了 sizes 数组的前半 ⟹ D 端后半个
    区域残留旧数据 = **静默乱码**。
    """
    os.environ["MOCK_INJECT_PARTIAL_WRITE"] = "1"
    with pytest.raises(ValidationError, match="CV1.*短搬"):
        eng.batch_transfer_sync_read(
            "s", [_L0, _L0 + _STRIDE], [_L0 + 2 * _STRIDE, _L0 + 3 * _STRIDE],
            [_BLEN, _BLEN],
        )
    assert any(v["kind"] == "CV1" for v in get_violations())


def test_cp56_default_no_injection(eng) -> None:
    """契约 1：未设 env ⟹ 全块正常搬，零违例。"""
    eng.batch_transfer_sync_read("s", [_L0, _L0 + _STRIDE],
                                 [_L0 + 2 * _STRIDE, _L0 + 3 * _STRIDE],
                                 [_BLEN, _BLEN])
    assert get_violations() == []


# ============================================================
# CP54：时序倒置 ⟹ CV3 必须报
# ============================================================

def test_cp54_baseline_unrecorded_wait_is_legal() -> None:
    """★反"假阳性"：正常路径 wait 未 record 的事件是**合法阻塞等待**（不报）。"""
    from mock_torch_npu import npu_runtime as rt

    ev = rt.FakeEvent()
    ev.wait()  # 未注入 ⟹ 合法等待，不得 raise
    assert get_violations() == [], "正常路径的 wait 未 record 事件是合法的"


def test_cp54_event_early_caught_by_cv3() -> None:
    """★CP54：事件提前报"已完成" ⟹ **CV3** `order_ok` 必须报时序倒置。"""
    from mock_torch_npu import npu_runtime as rt

    os.environ["MOCK_INJECT_EVENT_EARLY"] = "1"
    ev = rt.FakeEvent()
    assert ev.query() is True, "注入后 query 应提前返 True"
    assert getattr(ev, "_injected_early", None) is True, "应置 CV3 判据标志"
    with pytest.raises(ValidationError, match="CV3.*时序倒置"):
        ev.wait()
    assert any(v["kind"] == "CV3" for v in get_violations())


def test_cp54_at_call_one_shot() -> None:
    """CP54：`_AT_CALL=1` ⟹ 第 1 次 query 命中，之后恢复。"""
    from mock_torch_npu import npu_runtime as rt

    os.environ["MOCK_INJECT_EVENT_EARLY_AT_CALL"] = "1"
    ev = rt.FakeEvent()
    assert ev.query() is True  # 第 1 次命中
    with pytest.raises(ValidationError):
        ev.wait()
    reset_violations()
    ev2 = rt.FakeEvent()
    assert ev2.query() is False, "第 2 个事件不该再被注入"
    assert get_violations() == []


def test_cp54_default_no_injection() -> None:
    """契约 1：未设 env ⟹ query 依 record 状态（未 record 为 False）。"""
    from mock_torch_npu import npu_runtime as rt

    ev = rt.FakeEvent()
    assert ev.query() is False
    ev.record()
    assert ev.query() is True
    assert getattr(ev, "_injected_early", None) is None


# ============================================================
# ★能力回归：校验器"能被关掉"证明违例真来自它（反自证）
# ============================================================

def test_cv4b_disabled_then_misalign_slips_through(eng, monkeypatch) -> None:
    """★反证（关校验器则漏）：关掉 CV4b ⟹ CP55 错位**静默通过**。

    ★为什么必须有这条：证明"违例是被 CV4b 抓到的"，而非别处碰巧 raise
    （否则测试自证）。关掉后必须**不**报 ⟹ 说明 raise 确实来自 CV4b。
    """
    import hardening as mv

    # 把 CV4b 换回恒真占位（模拟"校验器有洞"）
    from mock_mooncake import contract as c

    monkeypatch.setitem(c._VALIDATORS, "cv4_addressing", lambda *a, **k: True)
    os.environ["MOCK_INJECT_SILENT_MISALIGN"] = "OUT_OF_REGION"
    # 关掉 CV4b 后：越段错位**抓不到**（这就是"校验器有洞"的形态）
    rc = eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    assert rc == 0, "关掉 CV4b 后越段错位应静默通过（证明 raise 来自 CV4b）"


def test_cv4b_insufficient_info_skips_not_raises() -> None:
    """★回归门（2026-09-22 实测修正）：段**未声明 stride** ⟹ CV4b 跳过，不误报。

    ★为什么必须有这条：初版 CV4b 用 `region_sizes` 判"越界"，**不管 stride 是否
    声明** ⟹ 对"段被少声明容量"的合法场景**误报**（实测：阶段 5 的
    `test_s5_7_unresolvable_address_skips_not_raises` 挂了）。
    修正 = "stride 未声明 ⟹ 块网格未知 ⟹ 全部判据跳过"（与 CV2 同闸门）。
    本用例把该闸门钉死：再有人把判据 1 改成"只看 region_sizes"即 FAIL。
    """
    import hardening as mv
    from mock_mooncake import fake_engine as fe

    e = fe.MockTransferEngine()
    # ★注册段但**不声明 stride**（信息不足）
    e.register_memory(_L0, _STRIDE * 8)
    reset_violations()
    # 地址超出段长，但无 stride ⟹ 不得判越界（该段可能只是少声明了容量）
    e.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE],
                               [_BLEN])
    assert get_violations() == [], \
        f"未声明 stride 时 CV4b 应跳过（防误报），实得 {get_violations()}"


# ============================================================
# 契约 1 总检
# ============================================================

def test_contract1_no_env_all_clean(eng) -> None:
    """未设任何 `MOCK_INJECT_*` ⟹ 合法搬移零违例 + event 状态正常。"""
    from mock_torch_npu import npu_runtime as rt

    eng.batch_transfer_sync_read("s", [_L0], [_L0 + 2 * _STRIDE], [_BLEN])
    ev = rt.FakeEvent()
    assert ev.query() is False
    assert get_violations() == []
    assert faults.active_faults() == {}
