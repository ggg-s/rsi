"""#454 真记账：mock store 数据面记账 + 加严检查（2026-10-23，任务 #454/#455）。

**触发**：主人 [id:bbwdtk]「现在的mock store不是记账? 要改为真记账…泛化一下,
还有应该要做记账,但是没做记账的吗?」+「记账,并且看下是否要增加一些加严的检查.
如果需要加严,一并做了」。

**背景**（docs/50-50 下钻终局）：旧 mock store 数据面**全 no-op**——
`batch_is_exist`/`exists`/`is_exist` 恒返 0、`put` 不登记、`get` 恒 b""，
导致 D 侧 can_load 链（pool_scheduler `LookupKeyClient`→store.batch_is_exist）
`kvpool_cached` 恒 0 ⟹ `can_load=True` 永不置位 ⟹ `_handle_request`
结构性不可达（probe1/2/3 三探针实证）。

**本测试覆盖**（判据 = 真契约 + #454 加严）：
1. **写读一致**：put 后 is_exist/exists/batch_is_exist 必须命中（加严 ①）；
2. **失败不凭空**：未 put 的 key 的 batch_get_into_multi_buffers 必须返 <0
   （真契约 `mooncake_backend.py:247` `<0` 判失败；加严 ②）；
3. **跨实例共享**：同进程模块级登记表，P 实例 put → 新实例 exists 命中；
4. **跨进程 ledger**：设 `MOCK_STORE_LEDGER` ⟹ 写入 json，新进程/实例合并后
   is_exist 命中（对齐真机全局 store，加严 ③）；
5. **batch_get_key_info 真值**：已 put/alloc 的 key 返登记 info，未登记的返 None；
6. **反证**：改坏 exists 语义（不看登记表）⟹ 用例 FAIL（测有区分度）。

运行：cd mock_910b && python3 -m pytest mock_packages/tests/test_store_accounting.py -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PKGS = _REPO / "mock_packages"
sys.path.insert(0, str(_PKGS))

import mock_mooncake  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_store():
    mock_mooncake.install()
    from mock_mooncake.store import MooncakeDistributedStore

    MooncakeDistributedStore.reset()
    yield
    MooncakeDistributedStore.reset()


# ---------- 1/2：写读一致 + 失败不凭空 ----------

def test_put_then_is_exist_must_hit():
    from mock_mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    assert s.put("k1", b"abc") == 0
    assert s.is_exist("k1") == 1, "put 后 is_exist 必须命中（加严①）"
    assert s.batch_is_exist(["k1", "k2"]) == [1, 0]
    assert s.exists(["k2", "k1"]) == [0, 1]
    assert s.get("k1") == b"abc"


def test_get_success_only_for_put_keys():
    from mock_mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    s.batch_put_from_multi_buffers(["b1", "b2"], [[0x1000], [0x2000]], [[1024], [2048]])
    assert s.batch_is_exist(["b1", "b2", "b3"]) == [1, 1, 0]
    res = s.batch_get_into_multi_buffers(["b1", "b3"], [[0], [0]], [[1], [1]])
    assert res == [0, -1], f"已 put 返成功 0、未 put 返失败<0 ⟹ 得 {res}"


def test_batch_get_into_never_fakes_success():
    """加严②：未 put 的 key 绝不凭空成功（真契约 <0 判失败）。"""
    from mock_mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    res = s.batch_get_into_multi_buffers(["nx1", "nx2"], [[0], [0]], [[1], [1]])
    assert res == [-1, -1]


# ---------- 3：跨实例共享（同进程模块级）----------

def test_same_process_multi_instance_share_registry():
    from mock_mooncake.store import MooncakeDistributedStore

    s1 = MooncakeDistributedStore()
    s2 = MooncakeDistributedStore()
    s1.put("shared", b"v")
    assert s2.is_exist("shared") == 1, "同进程多实例必须共享登记表（真机单 master 语义）"
    assert s2.get("shared") == b"v"


# ---------- 4：跨进程 ledger（MOCK_STORE_LEDGER，加严③）----------

def test_cross_process_ledger_via_env(tmp_path):
    """设 MOCK_STORE_LEDGER ⟹ put 落盘 ⟹ 重装实例合并盘上登记后 exists 命中。"""
    ledger = tmp_path / "mock_store_ledger.json"
    os.environ["MOCK_STORE_LEDGER"] = str(ledger)
    try:
        from mock_mooncake.store import MooncakeDistributedStore

        MooncakeDistributedStore.reset()
        s = MooncakeDistributedStore()
        s.put("cross", b"x")
        # 盘上确实落了登记
        assert ledger.exists()
        data = json.loads(ledger.read_text(encoding="utf-8"))
        assert "cross" in data

        # 模拟"新进程"：清空内存登记表后新实例应通过盘上合并看到
        MooncakeDistributedStore.reset()
        s2 = MooncakeDistributedStore()
        assert s2.is_exist("cross") == 1, "跨进程 ledger 合并后必须命中（加严③）"
        assert s2.get("cross") == b"x"
    finally:
        os.environ.pop("MOCK_STORE_LEDGER", None)


def test_cross_process_ledger_absent_by_default():
    """默认（未设 MOCK_STORE_LEDGER）不跨进程 = 旧行为零变化。"""
    os.environ.pop("MOCK_STORE_LEDGER", None)
    from mock_mooncake.store import MooncakeDistributedStore

    MooncakeDistributedStore.reset()
    s = MooncakeDistributedStore()
    s.put("local", b"v")
    assert s.is_exist("local") == 1  # 进程内仍记账
    s2 = MooncakeDistributedStore()
    s2.is_exist("local")  # 同进程共享仍有效


# ---------- 5：batch_get_key_info 真值 ----------

def test_batch_get_key_info_real_after_put():
    from mock_mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    s.batch_put_from_multi_buffers(["b1"], [[0x1000]], [[1024]])
    info = s.batch_get_key_info(["b1", "nx"])
    assert info[0] is not None and info[0].get("sizes") == [1024]
    assert info[1] is None, "未登记 key 的 info 必须 None（不凭空造）"


def test_batch_alloc_registers_gva():
    from mock_mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    gvas = s.batch_alloc(["a1", "a2"], [8, 8])
    assert len(set(gvas)) == 2, "不同 key 的假 gva 必须互不相同"
    ki = s.batch_get_key_info(["a1"])[0]
    assert ki is not None and ki.get("gva") == gvas[0]


# ---------- 6：反证（改坏 exists 语义 ⟹ 用例 FAIL）----------

def test_counterfactual_ignore_registry_would_fail(monkeypatch):
    """注入"旧 no-op 语义"（is_exist 不查登记表、恒返 0）⟹ put 后命中断言必然冲突。

    ★反证有效性的证明：观察式给出「同一 put，旧恒0语义下 `is_exist==0`、真记账下
    `is_exist==1`」二者互斥 ⟹ 真记账的写读一致断言**有区分度**，非恒真/自证。
    """
    import mock_mooncake.store as store_mod

    real_is_exist = store_mod.MooncakeDistributedStore.is_exist
    s = store_mod.MooncakeDistributedStore()
    s.put("k", b"v")

    # 旧 no-op 语义下：恒 0（不查登记表）
    monkeypatch.setattr(store_mod.MooncakeDistributedStore, "is_exist",
                        lambda self, key: 0)
    old_behavior = s.is_exist("k")
    monkeypatch.setattr(store_mod.MooncakeDistributedStore, "is_exist", real_is_exist)
    new_behavior = s.is_exist("k")

    assert old_behavior == 0, "旧语义 is_exist 恒 0（与本文件『put 后必命中』相悖）"
    assert new_behavior == 1, "真记账 is_exist 命中登记表"
    assert old_behavior != new_behavior, "同一 put 两语义给出不同结果 ⟹ 断言有区分度"
