"""阶段 6 / J2 回归门：两门判据（`verdict()` + `aggregate()`）。

**本测试针对的痛点**（doc 31 §9 + SR10/SR15/SR18）：判据**不是"跑完不崩"**，
而是 **`PASS ⟺ 门① AND 门②`**：

| 门 | 判据 | 只做这一门的漏报 |
|---|---|---|
| **门①** | 调用计数 == 源码静态推导的预期值 | 漏"次数对但搬错块"（乱码） |
| **门②** | 校验器零违例 | 漏"该调没调" / "少跑一次" |

**断言的"真契约"（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）**：

1. **真账本**：门① 的数据来自**真** `mock_torch_npu.p4_ops` 的 JSONL 账本
   （`record()` 落盘 + `read_ledger()` 读回），**不是**测试自己造的 list
   ——否则就是"拿 mock 验 mock 自身"。本文件所有"真跑"用例都经
   `p4_ops.on_swap_blocks_batch(...)` 真记账后 `read_ledger()` 真读回。
2. **真字段口径**：`counts_from_ledger` 的口径必须对齐真账本字段
   （`op` 记 1 次调用 / `n` 记 `#items` / `total_bytes` 记 `#bytes`），
   字段名写错 ⟹ 聚合结果静默为空 ⟹ 门① 永远看到 0 次调用。
3. **真校验器开关**：门② 必须接**真** `hardening`，且**校验器关闭时
   ⟹ 门② 判 FAIL**（否则"关掉校验器"就成了永不失败的后门）。
4. **真互补性**：门① 与 门② 必须**互相独立** —— 存在"门①过而门②不过"
   和"门②过而门①不过"两种用例，证明两者**不是重复**。
5. **反证有效性**：把门① 的"双向比对"退回"只比 expected 侧"，
   或把门② 的"关闭即 FAIL"退回"关闭即 PASS"，测试必须 FAIL。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage6_verdict.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


# ============================================================
# 前置：装 mock + 真校验器 + 干净的账本
# ============================================================

@pytest.fixture(scope="module")
def v():
    """装好 mock 与阶段 5 校验器，返回 `hardening` 模块。"""
    import mock_bootstrap

    mock_bootstrap.install(strict=False)
    import hardening

    hardening.install()
    hardening.set_enabled(True)
    return hardening


@pytest.fixture()
def ledger_file(tmp_path, monkeypatch):
    """每用例独立的真账本文件（防跨用例串味）。

    ★monkeypatch `p4_ops.LEDGER_PATH` —— 让 `record()` 真写进 tmp 文件，
    再 `read_ledger()` 真读回，全程走真 I/O，不是内存 list。
    """
    import mock_torch_npu.p4_ops as p4

    p = tmp_path / "p4_ledger.jsonl"
    monkeypatch.setattr(p4, "LEDGER_PATH", p)
    return p


def _ledger_events():
    """从真账本真读回事件列表。"""
    from mock_torch_npu.p4_ops import read_ledger

    return read_ledger()


# ============================================================
# S6-V1 门①：真账本 → 真计数
# ============================================================

def test_s6_v1_counts_from_real_ledger(ledger_file):
    """★真跑：经 `p4_ops.on_swap_blocks_batch` 真记账 3 次 → 计数为 3。"""
    import torch

    from mock_torch_npu import p4_ops
    from hardening.verdict import counts_from_ledger

    src = torch.tensor([0x1000, 0x2000], dtype=torch.int64)
    dst = torch.tensor([0x3000, 0x4000], dtype=torch.int64)
    sizes = torch.tensor([4096, 4096], dtype=torch.int64)
    for _ in range(3):
        p4_ops.on_swap_blocks_batch(src, dst, sizes, 2)  # 2 = D2D

    counts = counts_from_ledger(_ledger_events())
    assert counts["swap_blocks_batch"] == 3, counts
    # ★真字段口径：n=2 每次 ⟹ #items 累加 6；total_bytes=8192 每次 ⟹ #bytes 累加 24576
    assert counts["swap_blocks_batch#items"] == 6, counts
    assert counts["swap_blocks_batch#bytes"] == 24576, counts


def test_s6_v1_counts_field_names_match_real_ledger(ledger_file):
    """★口径回归门：若聚合用的字段名与真账本不符，计数会静默为空。"""
    import torch

    from mock_torch_npu import p4_ops
    from hardening.verdict import counts_from_ledger

    p4_ops.on_swap_blocks_batch(
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([4096], dtype=torch.int64),
        2,
    )
    raw = _ledger_events()
    # 先断言真账本里确实有这几个字段（真契约存在性）
    assert raw and raw[-1]["op"] == "swap_blocks_batch"
    assert "n" in raw[-1] and "total_bytes" in raw[-1]

    counts = counts_from_ledger(raw)
    assert "swap_blocks_batch" in counts
    assert counts["swap_blocks_batch"] >= 1


def test_s6_v1_real_ledger_read_path(ledger_file, v):
    """★真读：`ledger=None` 时 `verdict()` 自读真账本（不靠测试喂数据）。"""
    import torch

    from mock_torch_npu import p4_ops
    from hardening.verdict import verdict

    p4_ops.on_swap_blocks_batch(
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([4096], dtype=torch.int64),
        2,
    )
    r = verdict({"swap_blocks_batch": 1}, ledger=None, scenario="self-read")
    assert r.gate1.passed, r.render()
    assert r.extra["actual_counts"]["swap_blocks_batch"] == 1


# ============================================================
# S6-V2 门①：双向比对（少了 / 多了都 FAIL）
# ============================================================

def test_s6_v2_gate1_exact_match_passes(v):
    """计数全匹配 ⟹ 门① PASS。"""
    from hardening.verdict import verdict

    r = verdict({"layer_forward": 43},
                ledger=[{"op": "layer_forward", "n": 1}] * 43)
    assert r.gate1.passed, r.render()
    assert r.code == "PASS", r.render()


def test_s6_v2_gate1_missing_call_fails(v):
    """★少调：预期 43 实到 42 ⟹ 门① FAIL（"该调没调"）。"""
    from hardening.verdict import verdict

    r = verdict({"layer_forward": 43},
                ledger=[{"op": "layer_forward"}] * 42)
    assert not r.gate1.passed
    assert "42" in r.gate1.detail and "43" in r.gate1.detail, r.gate1.detail
    assert r.code.startswith("FAIL(门①"), r.code


def test_s6_v2_gate1_extra_call_fails(v):
    """★多调：SR15 要求"执行次数和硬件一样" ⟹ 多调同样 FAIL。"""
    from hardening.verdict import verdict

    r = verdict({"layer_forward": 43},
                ledger=[{"op": "layer_forward"}] * 44)
    assert not r.gate1.passed, r.gate1.detail


def test_s6_v2_gate1_unexpected_op_fails(v):
    """★多余 op：走了真机不会走的路径 ⟹ FAIL。"""
    from hardening.verdict import verdict

    r = verdict({"a": 1}, ledger=[{"op": "a"}, {"op": "b"}])
    assert not r.gate1.passed
    assert "多余" in r.gate1.detail and "b" in r.gate1.detail, r.gate1.detail


def test_s6_v2_gate1_none_expected_is_fail_not_pass(v):
    """★不许省略：`expected=None` ⟹ 门① FAIL（禁"静默算过"）。"""
    from hardening.verdict import verdict

    r = verdict(None, ledger=[])
    assert not r.gate1.passed
    assert "未提供预期值" in r.gate1.detail, r.gate1.detail


def test_s6_v2_gate1_ignores_items_bytes_suffix(v):
    """★口径：`#items` / `#bytes` 是内容量，不是调用计数，不参与门① 多余判定。"""
    from hardening.verdict import verdict

    r = verdict({"x": 1}, ledger=[{"op": "x", "n": 5, "total_bytes": 99}])
    assert r.gate1.passed, r.gate1.detail


# ============================================================
# S6-V3 门②：真校验器 + 关闭即 FAIL
# ============================================================

def test_s6_v3_gate2_zero_violations_passes(v):
    """真校验器零违例 ⟹ 门② PASS。"""
    from hardening.verdict import verdict

    v.reset_violations()
    r = verdict({"x": 1}, ledger=[{"op": "x"}])
    assert r.gate2.passed, r.gate2.detail


def test_s6_v3_gate2_real_violation_fails(v):
    """★真跑：经真 `hardening` 造一条真违例 ⟹ 门② FAIL 且带出 kind。"""
    from hardening.verdict import verdict
    from mock_mooncake.fake_engine import MockTransferEngine

    import hardening

    v.reset_violations()
    eng = MockTransferEngine()
    eng.initialize("mock-host", "tcp", "cpu")
    # 两层不同 block_len：超搬必须被抓（阶段 5 的 CV1 强判据）
    eng.register_memory(0x1000_0000, 0x1000 * 2048, stride=0x1000, block_len=4096)
    eng.register_memory(0x2000_0000, 0x1000 * 2048, stride=0x1000, block_len=8192)
    with pytest.raises(Exception):
        eng.batch_transfer_sync_write("s", [0x1000_0000 + 3 * 0x1000],
                                      [0x1000_0000 + 3 * 0x1000], [9999])
    assert hardening.get_violations(), "真违例未产生 ⟹ 门② 无从判定"

    r = verdict({"x": 0}, ledger=[])
    assert not r.gate2.passed, r.gate2.detail
    assert "共" in r.gate2.detail or "[" in r.gate2.detail, r.gate2.detail


def test_s6_v3_gate2_disabled_validator_is_fail(v):
    """★核心保险：校验器**被关掉** ⟹ 门② FAIL（禁"关掉校验器 = PASS"后门）。"""
    from hardening.verdict import verdict

    v.set_enabled(False)
    try:
        r = verdict({"x": 1}, ledger=[{"op": "x"}])
        assert not r.gate2.passed, r.gate2.detail
        assert "未启用" in r.gate2.detail, r.gate2.detail
    finally:
        v.set_enabled(True)


def test_s6_v3_gate2_allow_disabled_only_for_counterfactual(v):
    """反证专用开关：显式 `allow_disabled_validator=True` 才允许关闭时判定。

    ★注意：该开关只豁免"校验器未启用"这一条，**不豁免已存在的违例**
    ——所以本用例先 `reset_violations()`，否则会被前序用例的残留违例影响。
    """
    from hardening.verdict import verdict

    v.reset_violations()
    v.set_enabled(False)
    try:
        r = verdict({"x": 1}, ledger=[{"op": "x"}],
                    allow_disabled_validator=True)
        assert r.gate2.passed, r.gate2.detail
    finally:
        v.set_enabled(True)


# ============================================================
# S6-V4 两门互补（证明不是重复）
# ============================================================

def test_s6_v4_gate1_pass_gate2_fail(v):
    """★互补面 1：次数对（门①过）但数据错（门②不过）⟹ 整体 FAIL。"""
    from hardening.verdict import verdict

    v.reset_violations()
    # ★真接口：`_violate(kind, detail)` 记账**并 raise**（先记账后 raise）
    with pytest.raises(Exception):
        v._violate("CV1_test", "人为造的乱码违例")
    try:
        r = verdict({"x": 1}, ledger=[{"op": "x"}])
        assert r.gate1.passed, r.gate1.detail
        assert not r.gate2.passed, r.gate2.detail
        assert r.code.startswith("FAIL(门②"), r.code
    finally:
        v.reset_violations()


def test_s6_v4_gate2_pass_gate1_fail(v):
    """★互补面 2：零违例（门②过）但少跑一次（门①不过）⟹ 整体 FAIL。"""
    from hardening.verdict import verdict

    v.reset_violations()
    r = verdict({"swap_blocks_batch": 43},
                ledger=[{"op": "swap_blocks_batch"}] * 42)
    assert r.gate2.passed, r.gate2.detail
    assert not r.gate1.passed, r.gate1.detail
    assert r.code.startswith("FAIL(门①"), r.code


def test_s6_v4_pass_requires_both_gates(v):
    """`PASS ⟺ 门① AND 门②`（SR10）—— 真值表穷举。"""
    from hardening.verdict import GateResult, Verdict

    combos = [(True, True), (True, False), (False, True), (False, False)]
    for g1, g2 in combos:
        vd = Verdict(GateResult("①", g1, ""), GateResult("②", g2, ""))
        assert vd.passed == (g1 and g2), (g1, g2)


# ============================================================
# S6-V5 多进程聚合（SR18-Q3）
# ============================================================

def test_s6_v5_aggregate_any_violation_is_global_failure(v):
    """★任一 worker 违例 = 全局失败（不是"多数通过"）。"""
    from hardening.verdict import GateResult, Verdict, aggregate

    ok = Verdict(GateResult("①", True, "ok"), GateResult("②", True, "ok"))
    bad = Verdict(GateResult("①", True, "ok"), GateResult("②", False, "乱码"))
    agg = aggregate([ok, ok, bad])
    assert not agg.passed
    assert "1/3" in agg.gate2.detail, agg.gate2.detail


def test_s6_v5_aggregate_all_pass(v):
    """全 worker 通过 ⟹ 聚合 PASS。"""
    from hardening.verdict import GateResult, Verdict, aggregate

    ok = Verdict(GateResult("①", True, "ok"), GateResult("②", True, "ok"))
    agg = aggregate([ok, ok])
    assert agg.passed, agg.render()
    assert agg.extra["workers"] == ["PASS", "PASS"]


def test_s6_v5_aggregate_empty_is_fail(v):
    """空聚合 ⟹ FAIL（禁"没 worker = 过"）。"""
    from hardening.verdict import aggregate

    agg = aggregate([])
    assert not agg.passed
    assert agg.code != "PASS"


# ============================================================
# S6-V6 落盘 / 读回（多进程真用途）
# ============================================================

def test_s6_v6_write_read_roundtrip(v, tmp_path):
    """★真 I/O：`write_verdict` → `read_verdict` → `aggregate` 保住判决。"""
    from hardening.verdict import (
        aggregate, read_verdict, verdict, write_verdict,
    )

    v.reset_violations()
    r = verdict({"x": 1}, ledger=[{"op": "x"}], scenario="roundtrip")
    p = tmp_path / "w0.json"
    write_verdict(r, p)
    back = read_verdict(p)
    assert back.passed == r.passed
    assert back.code == r.code
    assert back.extra["scenario"] == "roundtrip"

    agg = aggregate([back])
    assert agg.passed, agg.render()


def test_s6_v6_ledger_path_real_env(ledger_file):
    """★真契约：`ledger_path()` 返回的是 `LEDGER_PATH`（真源码真接口）。"""
    from mock_torch_npu import p4_ops

    assert p4_ops.ledger_path() == str(ledger_file)


# ============================================================
# 反证（证明测试有区分度）
# ============================================================

def test_cf_gate1_single_direction_would_miss_extra(monkeypatch, v):
    """反证：门① 若只比 expected 侧（不比多余 op），`b` 会被漏掉 —— 证"多余"分支有效。

    做法：动态替换 `_gate1` 为单方向版本，确认本文件的 `unexpected_op` 用例会 FAIL。
    """
    from hardening import verdict as vmod

    def _one_way(expected, actual):
        if expected is None:
            return vmod.GateResult("①", False, "no expected")
        missing = {k: val for k, val in expected.items()
                   if actual.get(k, 0) != val}
        return vmod.GateResult("①", not missing, f"missing={missing}")

    monkeypatch.setattr(vmod, "_gate1", _one_way)
    r = vmod.verdict({"a": 1}, ledger=[{"op": "a"}, {"op": "b"}])
    # 单方向版本会误判为 PASS ⟹ 正是本文件 `unexpected_op` 用例要挡住的回归
    assert r.gate1.passed, "反证前提：单方向版本确实漏掉多余 op"
    # 而真版本（未 monkeypatch 时）判 FAIL —— 见 test_s6_v2_gate1_unexpected_op_fails