"""CV13 失败 → invalid 登记闭环 —— 判据 + 单组 NA + 组数推导（2026-11-23）。

覆盖 C48-001：多组 get 失败只打日志、不进 invalid set，重算收不到。
"""

from __future__ import annotations

from types import SimpleNamespace

import hardening as H


def _kinds() -> list[str]:
    return [v["kind"] for v in H.get_violations()]


def test_multi_group_failure_without_registration_is_flagged():
    H.reset_cv13_pending()
    H.note_failed_blocks_for_closure([3465], session="KVPoolWorker")
    n = H.judge_failure_closure(kind="get", n_groups=6,
                                invalid_blocks=[], session="KVPoolWorker")
    assert n == 1
    assert "CV13-failure-closure" in _kinds()


def test_multi_group_failure_with_registration_is_clean():
    H.reset_cv13_pending()
    H.note_failed_blocks_for_closure([3465], session="KVPoolWorker")
    n = H.judge_failure_closure(kind="get", n_groups=6,
                                invalid_blocks=[3465], session="KVPoolWorker")
    assert n == 0


def test_single_group_is_na():
    H.reset_cv13_pending()
    H.note_failed_blocks_for_closure([5, 6, 7], session="GLM")
    n = H.judge_failure_closure(kind="get", n_groups=1,
                                invalid_blocks=[], session="GLM")
    assert n == 0
    assert any("单组分支" in note for note in H.spi.na_notes())


def test_unknown_group_count_is_na():
    H.reset_cv13_pending()
    H.note_failed_blocks_for_closure([1], session="unknown")
    n = H.judge_failure_closure(kind="get", n_groups=None,
                                invalid_blocks=[], session="unknown")
    assert n == 0
    assert any("组数未知" in note for note in H.spi.na_notes())


def test_cv13_n_groups_prefers_explicit_count():
    assert H._cv13_n_groups(SimpleNamespace(num_kv_cache_groups=6)) == 6
    assert H._cv13_n_groups(
        SimpleNamespace(n_kv_cache_groups=2)) == 2
    assert H._cv13_n_groups(
        SimpleNamespace(grouped_block_size=[32, 32, 32, 32, 2, 8])) == 6
    assert H._cv13_n_groups(SimpleNamespace()) is None
