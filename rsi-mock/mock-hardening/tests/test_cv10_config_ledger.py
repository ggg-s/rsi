"""CV10 配置/容量账本一致性 —— 判据 + 反证 + 假模块挂点（2026-11-23）。

覆盖 R9：混合 `UniformTypeKVCacheSpecs` 组被扁平化为任意叶层后，容量代理
按叶页×层数计算，账本不再形式无关（4160B×42=174,720 vs 775,488B，8.09× 低估）。
"""

from __future__ import annotations

import sys
import types

import hardening as H


def _kinds() -> list[str]:
    return [v["kind"] for v in H.get_violations()]


def test_mixed_wrapper_group_is_flagged():
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=775_488,
        leaf_page_bytes=[4160] * 21 + [32768] * 21,
        n_layers=42, n_wrapper_groups=1, is_wrapper=True)
    H.record_kv_cache_group_ledger(
        side="flat", group_index=0, group_page_bytes=4160,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=0, is_wrapper=False)
    n = H.judge_config_ledger()
    assert n >= 2, f"混合组应同时命中'混合叶页'与'接缝组页'，实际 {n}"
    assert "CV10-config-ledger" in _kinds()
    joined = " ".join(v["detail"] for v in H.get_violations())
    assert "低估 4.438" in joined, joined


def test_uniform_wrapper_is_clean():
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=4160 * 42,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=1, is_wrapper=True)
    assert H.judge_config_ledger() == 0


def test_uniform_wrapper_seam_is_clean():
    """★均匀包装组扁平化后 单叶×层数 == 原组页 ⟹ 容量代理不受影响，不得报违例。"""
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=4160 * 42,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=1, is_wrapper=True)
    H.record_kv_cache_group_ledger(
        side="flat", group_index=0, group_page_bytes=4160,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=0, is_wrapper=False)
    assert H.judge_config_ledger() == 0


def test_seam_wrapper_flattening_alone_is_clean():
    """★wrapper 组 6→0 是 `generate_scheduler_kv_cache_config` 的正常扁平化。

    只要 扁平页×层数 == raw 组页，容量代理守恒 ⟹ 不得报违例。
    """
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=4160 * 42,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=6, is_wrapper=True)
    H.record_kv_cache_group_ledger(
        side="flat", group_index=0, group_page_bytes=4160,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=0, is_wrapper=False)
    assert H.judge_config_ledger() == 0


def test_seam_layer_count_mismatch_is_flagged():
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=4160 * 42,
        leaf_page_bytes=[4160] * 42, n_layers=42,
        n_wrapper_groups=1, is_wrapper=True)
    H.record_kv_cache_group_ledger(
        side="flat", group_index=0, group_page_bytes=4160,
        leaf_page_bytes=[4160] * 43, n_layers=43,
        n_wrapper_groups=0, is_wrapper=False)
    assert H.judge_config_ledger() >= 1
    assert any("层数" in v["detail"] for v in H.get_violations())


def test_missing_fields_are_na_not_pass():
    H.reset_cv10_ledger()
    H.record_kv_cache_group_ledger(
        side="raw", group_index=0, group_page_bytes=None,
        leaf_page_bytes=[], n_layers=None, is_wrapper=True)
    assert H.judge_config_ledger() == 0
    assert any("cv10" in n for n in H.spi.na_notes())


# ---------- 假模块挂点：generate_scheduler_kv_cache_config ----------

class _Leaf:
    def __init__(self, page: int) -> None:
        self.page_size_bytes = page
        self.block_size = 32


class _Wrap:
    def __init__(self, pages: list[int]) -> None:
        self.kv_cache_specs = {f"l{i}": _Leaf(p) for i, p in enumerate(pages)}
        self.page_size_bytes = sum(pages)
        self.block_size = 32


class _Group:
    def __init__(self, spec, n_layers: int = 42) -> None:
        self.kv_cache_spec = spec
        self.layer_names = [f"layer{i}" for i in range(n_layers)]


class _Cfg:
    def __init__(self, groups, num_blocks: int = 10573) -> None:
        self.kv_cache_groups = groups
        self.num_blocks = num_blocks


def test_install_hook_records_raw_and_flat(monkeypatch):
    fake = types.ModuleType("vllm.v1.core.kv_cache_utils")
    flat = _Cfg([_Group(_Leaf(4160))])
    raw = _Cfg([_Group(_Wrap([4160] * 21 + [32768] * 21))])
    fake.generate_scheduler_kv_cache_config = lambda configs: flat

    pkg = types.ModuleType("vllm")
    pkg.__path__ = []  # type: ignore[attr-defined]
    v1 = types.ModuleType("vllm.v1")
    v1.__path__ = []  # type: ignore[attr-defined]
    core = types.ModuleType("vllm.v1.core")
    core.__path__ = []  # type: ignore[attr-defined]
    core.kv_cache_utils = fake
    v1.core = core
    pkg.v1 = v1
    for name, mod in {
        "vllm": pkg, "vllm.v1": v1, "vllm.v1.core": core,
        "vllm.v1.core.kv_cache_utils": fake,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    H.reset_cv10_ledger()
    assert H.install_config_handoff_hook() is True
    out = fake.generate_scheduler_kv_cache_config([raw])
    assert out is flat
    sides = {r["side"] for r in H.get_cv10_ledger()}
    assert {"raw", "flat"} <= sides, sides
    assert H.judge_config_ledger(session="config-handoff") >= 1


def test_install_hook_returns_false_without_vllm(monkeypatch):
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.kv_cache_utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path), raising=False)
    # 无 vllm 时导入必然失败；返回 False 即为 NA，不伪造 PASS
    import importlib.util
    if importlib.util.find_spec("vllm") is not None:  # pragma: no cover - 有 vllm 的环境
        return
    assert H.install_config_handoff_hook() is False
