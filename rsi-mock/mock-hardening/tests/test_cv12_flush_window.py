"""CV12 offload flush/store 窗口 —— 判据 + 复活配对 + 假模块挂点（2026-11-23）。

覆盖 R5/R7/C48-003：flush 返回时仍有 pending store / copy 在飞 / 返回后才登记。
"""

from __future__ import annotations

import queue
import sys
import types

import hardening as H


def _kinds() -> list[str]:
    return [v["kind"] for v in H.get_violations()]


def test_pending_store_at_return_is_flagged():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="return", pending_store_indices={1, 2},
                          in_flight_blocks=set(), store_hwm=-1,
                          queued_jobs=0, copy_keepalive=0)
    assert H.judge_flush_window() >= 1
    assert "CV12-flush-window" in _kinds()


def test_pending_within_hwm_is_clean():
    """★真源码 0.25.1：flush 只推进 hwm、不清 pending 集合。

    `<= store_hwm` 表示已同步完成，只是集合尚未被 get_finished 清理 ⟹ 不得报违例。
    """
    H.reset_cv12_ledger()
    H.record_flush_window(phase="return", pending_store_indices={1, 2},
                          in_flight_blocks=set(), store_hwm=2,
                          queued_jobs=0, copy_keepalive=0)
    assert H.judge_flush_window() == 0


def test_pending_without_hwm_is_na():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="return", pending_store_indices={1},
                          in_flight_blocks=set(), store_hwm=None,
                          queued_jobs=0, copy_keepalive=0)
    assert H.judge_flush_window() == 0
    assert any("cv12" in n for n in H.spi.na_notes())


def test_copy_in_flight_at_return_is_flagged():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="return", pending_store_indices=set(),
                          in_flight_blocks=set(), store_hwm=3,
                          queued_jobs=0, copy_keepalive=4)
    assert H.judge_flush_window() == 1
    assert any("copy 在飞" in v["detail"] for v in H.get_violations())


def test_drain_control_is_clean():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="enter", in_flight_blocks={7, 8},
                          pending_store_indices={1}, store_hwm=0)
    H.record_flush_window(phase="return", in_flight_blocks=set(),
                          pending_store_indices=set(), store_hwm=1,
                          queued_jobs=0, copy_keepalive=0,
                          registered_blocks={7, 8})
    assert H.judge_flush_window() == 0


def test_revival_after_return_is_flagged():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="enter", in_flight_blocks={7, 8},
                          pending_store_indices={1})
    H.record_flush_window(phase="return", in_flight_blocks=set(),
                          pending_store_indices=set(), store_hwm=-1,
                          queued_jobs=0, copy_keepalive=0,
                          registered_blocks={7})
    assert H.judge_flush_window() == 1
    assert any("返回后才复活" in v["detail"] for v in H.get_violations())


def test_all_fields_missing_is_na():
    H.reset_cv12_ledger()
    H.record_flush_window(phase="return")
    assert H.judge_flush_window() == 0
    assert any("cv12" in n for n in H.spi.na_notes())


# ---------- 假模块挂点 ----------

def _install_fake_worker(monkeypatch, pending, keep_alive):
    mod = types.ModuleType("vllm.v1.simple_kv_offload.worker")

    class _Backend:
        def __init__(self) -> None:
            self._queue = queue.Queue()
            self._keep_alive = list(keep_alive)

    class _Worker:
        def __init__(self) -> None:
            self._pending_store_event_indices = set(pending)
            self._store_hwm = -1
            self._backend = _Backend()

        def _flush_and_sync_all(self):
            return "flushed"

    mod.SimpleCPUOffloadWorker = _Worker
    mods = {}
    for name in ("vllm", "vllm.v1", "vllm.v1.simple_kv_offload"):
        mods[name] = types.ModuleType(name)
        mods[name].__path__ = []  # type: ignore[attr-defined]
    mods["vllm.v1.simple_kv_offload.worker"] = mod
    mods["vllm"].v1 = mods["vllm.v1"]
    mods["vllm.v1"].simple_kv_offload = mods["vllm.v1.simple_kv_offload"]
    mods["vllm.v1.simple_kv_offload"].worker = mod
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    return _Worker


def test_install_hook_records_enter_and_return(monkeypatch):
    Worker = _install_fake_worker(monkeypatch, pending={1}, keep_alive=[object()])
    H.reset_cv12_ledger()
    assert H.install_flush_window_hook() is True
    assert Worker()._flush_and_sync_all() == "flushed"
    phases = [r["phase"] for r in H.get_cv12_ledger()]
    assert phases == ["enter", "return"], phases
    assert H.judge_flush_window(session="flush-window") >= 2


def test_install_hook_clean_window(monkeypatch):
    Worker = _install_fake_worker(monkeypatch, pending=set(), keep_alive=[])
    H.reset_cv12_ledger()
    assert H.install_flush_window_hook() is True
    Worker()._flush_and_sync_all()
    assert H.judge_flush_window(session="flush-window") == 0
