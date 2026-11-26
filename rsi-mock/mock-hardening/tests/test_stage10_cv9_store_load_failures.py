"""批次 B-B3（#445）CV9：AscendStore store/load 失败显式化判据。

## 为什么（主人 2026-10-22 全自动批次，对抗点 13 同域 store/load 全链失败显式化）

c48smg 变体卸载端 = **AscendStoreConnector**（非 SimpleCPUOffload），其 store/load 失败
链此前 mock **零观测**（无失败账本/无判定）。上游失败链（亲验，2026-10-22）：
- 写入：`pool_worker.py:851/866/1233` + `kv_transfer.py:943/959` → `_invalid_block_ids`
- 计算入口：`kv_transfer.py:1590 record_failed_blocks`（模块级唯一，`zip` 按 `code!=0` 收集）
- 消费：`pool_worker.py:1401 KVPoolWorker.get_block_ids_with_load_errors`（消费式取走+清空）
- 显式化闭环：`recompute_scheduler.py:916/920 _handle_invalid_blocks` → `:964` skip 失败 req 重算
- ★缺口：hybrid 多组失败（`:852-862/:868-875/:1236+`）只 `logger.error` 不进 invalid set
  ⟹ recompute 收不到 ⟹ 该形态失败静默（CV9(C) 记账观察）。

## 判据（观察式：只记录不阻断，除判据违例外）
- (A) 消费≤写自洽：消费到失败块但进程内从无写入记录 ⟹ 凭空（违例 raise）
- (B) 范围几何：失败块 ∈ [1, num_blocks)，越界/为 null ⟹ 违例 raise（信息充分性闸门）
- (C) hybrid 缺口记账：`note_load_failure_ungathered`（只记账不违例，诚实标缺口）
- (D) 重算闭环标记：`note_recompute_invalid_blocks`（recompute 消费到失败块 ⟹ 显式化闭环达成）

区分度反证：越界必 raise / 凭空必 raise（改坏判据 ⟹ 对应断言 FAIL）+ 源码静态锁死 hook 三挂点。
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mock_packages"))

import hardening as mv  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_cv9():
    mv.reset_store_load_failures()
    # 关闭全局违例落盘（避免污染别的测试），但保留进程内 _VIOLATIONS
    os.environ.pop("MOCK_ASCEND_STORE_FAIL_LEDGER", None)
    yield
    mv.reset_store_load_failures()


def _violation_kinds():
    return [v["kind"] for v in mv.get_violations()]


# ---------------- 判据(B)：范围 ----------------
def test_cv9_valid_failure_block_in_range_ok():
    """正门：失败块在合法范围 [1, num_blocks) ⟹ 不违例。"""
    assert mv.record_store_load_failure([3, 7], source="t", num_blocks=10) is True
    recs = mv.get_store_load_failures()
    assert len(recs) == 1
    assert recs[0]["blocks"] == [3, 7]
    assert _violation_kinds() == []


def test_cf_cv9_out_of_range_is_load_bearing():
    """区分度反证：越界块（0 / == num_blocks）必被范围判据抓（改坏判据 ⟹ 本用例 FAIL）。"""
    for bad in ([0], [10], [-1], [3, 0]):
        mv.reset_store_load_failures()
        with pytest.raises(mv.ValidationError) as ei:
            mv.record_store_load_failure(bad, source="t", num_blocks=10)
        assert ei.value.args[0].startswith("[CV9-store-load-failure]"), ei.value.args[0]
    assert "CV9-store-load-failure" in _violation_kinds()


def test_cv9_range_skipped_when_geometry_absent():
    """信息充分性闸门：未给 num_blocks ⟹ 跳过范围判据（不猜不误报）。"""
    assert mv.record_store_load_failure([3, 7], source="t") is True
    assert _violation_kinds() == []


# ---------------- 判据(A)：消费≤写自洽 ----------------
def test_cv9_consume_without_write_is_phantom():
    """区分度反证：消费到失败块但无任何写入记录 ⟹ 凭空失败（违例 raise）。"""
    with pytest.raises(mv.ValidationError):
        mv.record_store_load_consume({3, 4}, session="KVPoolWorker")
    assert "CV9-store-load-failure" in _violation_kinds()


def test_cv9_consume_after_write_ok():
    """正门：先写后消（块在写入账本内）⟹ 不违例。"""
    assert mv.record_store_load_failure([3, 4], source="t", num_blocks=10) is True
    assert mv.record_store_load_consume({3}, session="KVPoolWorker") is True
    assert _violation_kinds() == []
    calls = mv.get_cv9_consume_calls()
    assert len(calls) == 1 and calls[0]["blocks"] == [3]


# ---------------- 判据(C)：hybrid 缺口记账 ----------------
def test_cv9_ungathered_ledger_only():
    """正门：缺口记账只记账不违例（诚实标显式化缺口）。"""
    mv.note_load_failure_ungathered({5, 9}, source="hybrid-gt1", reason="multi-group")
    assert _violation_kinds() == []
    u = mv.get_cv9_ungathered()
    assert len(u) == 1 and u[0]["blocks"] == [5, 9]


# ---------------- 判据(D)：重算闭环标记 ----------------
def test_cv9_recompute_note_counts():
    mv.note_recompute_invalid_blocks(2, session="RecomputeScheduler")
    assert mv.get_cv9_recompute_calls() == 1


# ---------------- 账本落盘（跨进程可审计） ----------------
def test_cv9_ledger_env_roundtrip():
    """正门：MOCK_ASCEND_STORE_FAIL_LEDGER 落盘 JSONL 可解析且事件类型正确。"""
    with tempfile.TemporaryDirectory() as td:
        led = str(Path(td) / "ascend_store_fail.jsonl")
        os.environ["MOCK_ASCEND_STORE_FAIL_LEDGER"] = led
        mv.record_store_load_failure([2, 8], source="record_failed_blocks", num_blocks=10)
        mv.note_load_failure_ungathered({1}, source="hybrid", reason="gt1")
        mv.note_recompute_invalid_blocks(1)
        lines = [json.loads(l) for l in Path(led).read_text().splitlines() if l.strip()]
        evs = [l["event"] for l in lines]
        assert evs == ["store_load_failure", "load_failure_ungathered", "recompute_invalid_blocks"]
        assert lines[0]["blocks"] == [2, 8]


# ---------------- hook 静态锁死（3 挂点 + 宿主类名，防真部署静默失效） ----------------

def test_cv9_hook_wraps_three_structural_points():
    """静态锁死：install_store_load_failure_hook 必须包 3 个结构性入口（防名字清单漂移）。"""
    src = Path(mv.__file__).read_text(encoding="utf-8")
    for token in (
        "record_failed_blocks",                       # 写侧：失败计算唯一入口
        "get_block_ids_with_load_errors",             # 消侧：消费 API
        "_handle_invalid_blocks",                     # 闭环：recompute
        "KVPoolWorker",                               # 宿主类（pool_worker.py:80）
        "RecomputeScheduler",                         # 宿主类（recompute_scheduler.py）
        'def _rec(block_ids, ret_codes)',             # 写侧包装
        'def _get(self)',                             # 消侧包装
    ):
        assert token in src, f"CV9 hook 缺关键挂点/宿主引用: {token}"


def test_cv9_hook_does_not_require_vllm_local():
    """本机（无 vllm）install 返回 False 而非异常（尽力而为契约）。"""
    try:
        ok = mv.install_store_load_failure_hook()
    except Exception as ex:  # pragma: no cover - 不应走到
        pytest.fail(f"install_store_load_failure_hook 在无 vllm 本机不应抛异常，got {ex!r}")
    assert isinstance(ok, bool)
