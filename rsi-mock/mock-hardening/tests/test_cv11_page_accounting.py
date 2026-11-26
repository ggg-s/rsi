"""CV11 页/块记账不变量 —— 判据 + R1 闸门 + 假模块挂点（2026-11-23）。

覆盖 R1/R2/R3：满页未哈希、导出未落盘、ratio 组命中恒 0。
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import hardening as H


def _kinds() -> list[str]:
    return [v["kind"] for v in H.get_violations()]


def test_full_page_without_hash_is_flagged():
    H.reset_cv11_ledger()
    H.record_page_state(group=0, block_id=7, filled_tokens=32, page_tokens=32,
                        hashable=False, stored=False, exported=False)
    assert H.judge_page_accounting() == 1
    assert "CV11-page-accounting" in _kinds()


def test_exported_without_store_is_flagged():
    H.reset_cv11_ledger()
    H.record_page_state(group=0, block_id=8, filled_tokens=32, page_tokens=32,
                        hashable=True, stored=False, exported=True)
    assert H.judge_page_accounting() == 1
    assert any("页缺口" in v["detail"] for v in H.get_violations())


def test_healthy_page_is_clean():
    H.reset_cv11_ledger()
    H.record_page_state(group=0, block_id=9, filled_tokens=32, page_tokens=32,
                        hashable=True, stored=True, exported=True)
    assert H.judge_page_accounting() == 0


def test_overflow_and_negative_are_flagged():
    H.reset_cv11_ledger()
    H.record_page_state(group=0, block_id=10, filled_tokens=33, page_tokens=32)
    H.record_page_state(group=0, block_id=11, filled_tokens=-1, page_tokens=32)
    assert H.judge_page_accounting() == 2


def test_missing_page_tokens_is_na():
    H.reset_cv11_ledger()
    H.record_page_state(group=0, block_id=12, filled_tokens=32, page_tokens=None)
    assert H.judge_page_accounting() == 0
    assert any("cv11" in n for n in H.spi.na_notes())


def test_r1_ratio_group_zero_hit_is_flagged():
    H.reset_cv11_ledger()
    H.record_cache_hit_groups(
        per_group_blocks=[3, 0], hit_len=96, max_hit_len=4096,
        group_page_tokens=[32, 4096], ratio_groups=[False, True])
    assert H.judge_cache_hit_ratio_gate() == 1
    assert any("R1" in v["detail"] for v in H.get_violations())


def test_r1_non_ratio_group_is_not_flagged():
    H.reset_cv11_ledger()
    H.record_cache_hit_groups(
        per_group_blocks=[3, 0], hit_len=96, max_hit_len=4096,
        group_page_tokens=[32, 32], ratio_groups=[False, False])
    assert H.judge_cache_hit_ratio_gate() == 0


# ---------- 假模块挂点 ----------

class _Blk:
    def __init__(self, h) -> None:
        self.block_hash = h


class _Pool:
    def __init__(self, hashes) -> None:
        self.blocks = [_Blk(h) for h in hashes]


class _Req:
    def __init__(self, computed: int) -> None:
        self.num_computed_tokens = computed


class _State:
    def __init__(self, computed: int) -> None:
        self.request = _Req(computed)
        self.block_ids = [[0, 1]]
        self.num_stored_blocks = [1]


def _install_fakes(monkeypatch, hashes, per_group=(3, 0)):
    mgr_mod = types.ModuleType("vllm.v1.simple_kv_offload.manager")
    spec = SimpleNamespace(block_size=32, compress_ratio=1)
    ratio_spec = SimpleNamespace(block_size=32, compress_ratio=128)

    class _Mgr:
        def __init__(self) -> None:
            self._reqs_to_store = {"r": _State(64)}
            self._gpu_block_pool = _Pool(hashes)
            self.kv_cache_config = SimpleNamespace(
                kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)])

        def _prepare_eager_store_specs(self, *a, **kw):
            return "ok"

    mgr_mod.SimpleCPUOffloadScheduler = _Mgr

    kc_mod = types.ModuleType("vllm.v1.core.kv_cache_coordinator")

    class _Coord:
        def __init__(self) -> None:
            self.kv_cache_groups = [
                SimpleNamespace(kv_cache_spec=spec),
                SimpleNamespace(kv_cache_spec=ratio_spec),
            ]
            # ★真源码 0.25.1 没有 max_hit_len 属性：它只是入参
            #   （`find_longest_cache_hit(block_hashes, max_cache_hit_length)`）

        def find_longest_cache_hit(self, block_hashes=None,
                                   max_cache_hit_length=None):
            hit_blocks = [list(range(per_group[0])), list(range(per_group[1]))]
            return (tuple(hit_blocks), 96)

    kc_mod.HybridKVCacheCoordinator = _Coord

    mods = {}
    for name in ("vllm", "vllm.v1", "vllm.v1.simple_kv_offload", "vllm.v1.core"):
        mods[name] = types.ModuleType(name)
        mods[name].__path__ = []  # type: ignore[attr-defined]
    mods["vllm.v1.simple_kv_offload.manager"] = mgr_mod
    mods["vllm.v1.core.kv_cache_coordinator"] = kc_mod
    mods["vllm"].v1 = mods["vllm.v1"]
    mods["vllm.v1"].simple_kv_offload = mods["vllm.v1.simple_kv_offload"]
    mods["vllm.v1"].core = mods["vllm.v1.core"]
    mods["vllm.v1.simple_kv_offload"].manager = mgr_mod
    mods["vllm.v1.core"].kv_cache_coordinator = kc_mod
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _Mgr, _Coord


def test_install_hook_records_page_state(monkeypatch):
    Mgr, _ = _install_fakes(monkeypatch, hashes=["h0", "h1"])
    H.reset_cv11_ledger()
    assert H.install_page_accounting_hook() is True
    m = Mgr()
    assert m._prepare_eager_store_specs() == "ok"
    pages = [r for r in H.get_cv11_ledger() if r.get("kind") == "page"]
    assert len(pages) == 2, pages
    assert H.judge_page_accounting(session="page-accounting") == 0


def test_install_hook_detects_full_unhashed_page(monkeypatch):
    Mgr, _ = _install_fakes(monkeypatch, hashes=["h0", None])
    H.reset_cv11_ledger()
    assert H.install_page_accounting_hook() is True
    Mgr()._prepare_eager_store_specs()
    assert H.judge_page_accounting(session="page-accounting") >= 1


def test_install_hook_records_r1_gate(monkeypatch):
    _, Coord = _install_fakes(monkeypatch, hashes=["h0", "h1"])
    H.reset_cv11_ledger()
    assert H.install_page_accounting_hook() is True
    # ★按真签名传参：max_hit_len 只能从入参取（协调器不保存该属性）
    Coord().find_longest_cache_hit([], 4096)
    assert H.judge_cache_hit_ratio_gate(session="page-accounting") == 1
