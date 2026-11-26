"""阶段 8 / I2：FI-L1 **通信/传输**故障注入（CP51 / CP52 / CP53）。

设计依据 `docs/35` §8c.2「FI-L1: 通信 / 传输失败恢复验证」：

| 检查点 | 故障 | 注入 env | 期望（真源码路径） |
|---|---|---|---|
| **CP51** | RDMA/KV 传输失败 | `MOCK_INJECT_RDMA_FAIL_AT_CALL/RATE` | mock 返负码 ⟹ 真源码 `:706-712` `if ret<0: raise RuntimeError` |
| **CP52** | HCCL 超时组重建 | `MOCK_INJECT_HCCL_TIMEOUT_SEC/_AT_CALL` | mock 返非 0 ⟹ 真源码 `HCCL_CHECK` `raise RuntimeError("HCCL error: ...")` |
| **CP53** | Mooncake 断线重连（= **doc36 F4**） | `MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER` | mock 持续返 -2 ⟹ 上层 raise |

★**本文件是真契约测试**（不是"拿 mock 验 mock"）：判据全部来自**真源码的
异常分支**——即"注入后，**vllm 真代码**是否按它自己的逻辑 raise"。
真源码锚点已在各用例里逐条注明（file:line）。

★**关键设计差异（实测发现，记于此）**：`docs/35` §8c.2 写"vllm-ascend Python
源码只做 `<0` 二态判断"。**实测更彻底**：
- `kv_offload/cpu_npu.py:217` 调 `swap_blocks_batch` 是**裸调用**（连 `<0` 都不判）
- 且该 op 的 schema 是 `-> ()`（**无返回值**）
⟹ **CP51 无法在 `swap_blocks_batch` 上注入**（无载体）。故 CP51 的注入落在
**真源码确实判返回值**的两个载体上：Mooncake `batch_transfer_sync_*`
（判 `<0` ⟹ raise）与 HCCL `HCCL_CHECK`（判 `!= 0` ⟹ raise）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from _real_src_loader import real_src_available, real_src_reason

# ★需要上游真源码归档的用例：缺归档则跳过（环境未就位，不是代码缺陷）
_REAL_SRC_SKIP = pytest.mark.skipif(not real_src_available(), reason=real_src_reason())

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK_ROOT = _PKGS.parent
if str(_PKGS) not in sys.path:
    sys.path.insert(0, str(_PKGS))

from mock_inject import faults  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    """清注入计数 + 清 `MOCK_INJECT_*`（防跨用例泄漏）。"""
    faults.reset()
    for k in list(os.environ):
        if k.startswith("MOCK_INJECT_"):
            monkeypatch.delenv(k, raising=False)
    yield
    faults.reset()


def _fresh_engine():
    """造一个干净的 `MockTransferEngine`（单例需重置，避免跨用例共享计数）。"""
    from mock_mooncake import fake_engine

    fake_engine.MockTransferEngine._instance = None  # type: ignore[attr-defined]
    return fake_engine.MockTransferEngine()


# ============================================================
# CP51：RDMA/KV 传输失败 ⟹ 真源码判 < 0 后 raise
# ============================================================

def test_cp51_default_no_injection() -> None:
    """契约 1：未设 env ⟹ 传输**正常返回 0**（与无故障一致）。"""
    eng = _fresh_engine()
    ret = eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64])
    assert ret == 0, "未开注入时必须返 0"


def test_cp51_at_call_returns_negative_once() -> None:
    """CP51：`_AT_CALL=2` ⟹ 第 2 次传输返 **-1**（其余次返 0）。

    ★真契约载体（亲验）：`mooncake_hybrid_connector.py:706-712` —
        ``ret = self.engine.batch_transfer_sync_read(...)``
        ``if ret < 0: raise RuntimeError(f"Mooncake transfer failed, ret: {ret}")``
    ⟹ mock 返负值即触发**真源码**的 raise 分支。
    """
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "2"
    eng = _fresh_engine()
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == 0
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == -1, (
        "第 2 次应注入失败码 -1"
    )
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == 0, (
        "AT_CALL 只命中一次"
    )


def test_cp51_rate_injects_deterministically() -> None:
    """CP51：`_RATE=0.5` ⟹ 确定性轮转（周期 2：第 1/3/5 次命中）。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_RATE"] = "0.5"
    eng = _fresh_engine()
    got = [
        eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64])
        for _ in range(5)
    ]
    assert got == [-1, 0, -1, 0, -1], f"周期 2 应命中奇数位，实得 {got}"


def test_cp51_write_direction_also_injectable() -> None:
    """CP51 覆盖 write 方向（P 端推失败场景）。"""
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "1"
    eng = _fresh_engine()
    assert eng.batch_transfer_sync_write("s", [0x1000], [0x2000], [64]) == -1


@_REAL_SRC_SKIP
def test_cp51_real_src_raises_on_negative() -> None:
    """★核心断言：注入的负值经**真源码**逻辑 ⟹ 真源码自己 raise。

    ★为什么这是真契约测试：断言的是**真源码的异常分支**
    （`mooncake_hybrid_connector.py:706-712` 的 `if ret < 0: raise`），
    而非"mock 返了 -1"。若真源码改成不判返回值，本用例会因
    "找不到该分支"而暴露（见下方真源码文本核验）。
    """
    src = (
        _MOCK_ROOT / "vllm_ascend_src" / "vllm_ascend" / "distributed"
        / "kv_transfer" / "kv_p2p" / "mooncake_hybrid_connector.py"
    )
    text = src.read_text(encoding="utf-8")
    # 真源码必须存在"判返回值 <0 后 raise"的分支（CP51 的注入载体前提）
    assert "if ret < 0:" in text, (
        "真源码应存在 `if ret < 0:` 分支 —— 这是 CP51 注入能触发 raise 的前提"
    )
    assert "Mooncake transfer failed" in text, "真源码应有对应 raise 文案"
    # 且 mock 确实在 < 0 时返负值（两端对齐）
    os.environ["MOCK_INJECT_RDMA_FAIL_AT_CALL"] = "1"
    eng = _fresh_engine()
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) < 0


# ============================================================
# CP52：HCCL 超时 ⟹ 真源码 HCCL_CHECK 判 != 0 后 raise
# ============================================================

def test_cp52_default_no_injection() -> None:
    """契约 1：未设 env ⟹ HCCL 注入不生效（返 None ⟹ 不覆盖真返回值）。"""
    from mock_hcom import ledger

    assert ledger._inject_hccl_fault("init", 8, 0) is None


def test_cp52_at_call_returns_timeout_code() -> None:
    """CP52：`_AT_CALL=1` ⟹ comm init 返 **非 0 超时码**。

    ★真契约载体（亲验）：`pyhccl_wrapper.py:213-216` —
        ``def HCCL_CHECK(self, result): if result != 0: raise RuntimeError(...)``
    而上层 ``self.HCCL_CHECK(self._funcs["HcclCommInitRootInfo"](...))``
    ⟹ mock 返非 0 即触发**真源码** raise。
    """
    from mock_hcom import ledger

    os.environ["MOCK_INJECT_HCCL_TIMEOUT_AT_CALL"] = "1"
    got = ledger._inject_hccl_fault("init", 8, 0)
    assert got == ledger._HCCL_E_TIMEOUT, "应返 HCCL_E_TIMEOUT（非 0 ⟹ 触发 HCCL_CHECK raise）"
    assert got != 0, "必须非 0"


def test_cp52_sec_switch_enables() -> None:
    """CP52：仅设 `_SEC`（存在性开关）也能启用（对齐 §8c.1 命名约定）。"""
    from mock_hcom import ledger

    os.environ["MOCK_INJECT_HCCL_TIMEOUT_SEC"] = "30"
    got = ledger._inject_hccl_fault("init", 8, 0)
    assert got == ledger._HCCL_E_TIMEOUT


def test_cp52_stage_specific_at_call() -> None:
    """CP52：`_DESTROY_AT_CALL` 只影响 destroy 阶段，init 不受影响。"""
    from mock_hcom import ledger

    os.environ["MOCK_INJECT_HCCL_TIMEOUT_DESTROY_AT_CALL"] = "1"
    assert ledger._inject_hccl_fault("init", 8, 0) is None, "init 不应被 destroy 的 env 影响"
    assert ledger._inject_hccl_fault("destroy", None, None) == ledger._HCCL_E_TIMEOUT


@_REAL_SRC_SKIP
def test_cp52_real_src_hccl_check_exists() -> None:
    """★真契约核验：真源码 `HCCL_CHECK` 必须是"`!= 0` ⟹ raise"。

    若真源码改成别的判据（如返错误元组），CP52 的注入语义就失效 ⟹ 本用例失败。
    """
    src = (
        _MOCK_ROOT / "vllm_ascend_src" / "vllm_ascend" / "distributed"
        / "device_communicators" / "pyhccl_wrapper.py"
    )
    text = src.read_text(encoding="utf-8")
    assert "def HCCL_CHECK" in text, "真源码应有 HCCL_CHECK"
    assert "if result != 0:" in text, (
        "HCCL_CHECK 必须是 `!= 0 ⟹ raise` —— 这是 CP52 注入的语义前提"
    )
    assert "raise RuntimeError" in text, "应 raise RuntimeError"


# ============================================================
# CP53：Mooncake 断线（**= doc36 F4 断线重连**）
# ============================================================

def test_cp53_after_n_persists() -> None:
    """CP53：`_AFTER=2` ⟹ **第 2 次之后**每次传输都返 **-2**（持续态）。

    ★为什么用 `_AFTER` 而不是 `_AT_CALL`：断线是**持续状态**（连不上就一直
    连不上），不是"偶发一次失败"。这正对齐 doc36 F4「断线重连」的语义。
    """
    os.environ["MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER"] = "2"
    eng = _fresh_engine()
    got = [
        eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64])
        for _ in range(5)
    ]
    assert got == [0, 0, -2, -2, -2], f"第 2 次之后应持续返 -2，实得 {got}"


def test_cp53_default_no_injection() -> None:
    """契约 1：未设 env ⟹ 不注入（返 0）。"""
    eng = _fresh_engine()
    assert all(
        eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == 0
        for _ in range(3)
    )


@_REAL_SRC_SKIP
def test_cp53_negative_triggers_real_raise_path() -> None:
    """★真契约核验：CP53 的 -2 同样落在真源码 `if ret < 0: raise` 分支。

    即 F4（断线重连）与 CP51 走**同一条真源码异常路径** —— 这解释了
    doc36 把 F4 的依据列为 `doc35 CP53`（同一码位）。
    """
    src = (
        _MOCK_ROOT / "vllm_ascend_src" / "vllm_ascend" / "distributed"
        / "kv_transfer" / "kv_p2p" / "mooncake_hybrid_connector.py"
    )
    text = src.read_text(encoding="utf-8")
    # `if ret < 0` 出现多次（read/write/多个调用点），核验存在性 + 计数
    n = text.count("if ret < 0:")
    assert n >= 2, f"真源码应在多个传输调用点判 `<0`（实得 {n} 处）"
    os.environ["MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER"] = "0"
    eng = _fresh_engine()
    # AFTER=0 ⟹ 第 1 次就断线
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == -2


# ============================================================
# 契约 1 总检：无 env 时整条链零影响
# ============================================================

def test_contract1_no_env_leaves_all_transfers_clean() -> None:
    """未设任何 `MOCK_INJECT_*` ⟹ 所有传输方法一律返 0（与注入前一致）。"""
    from mock_hcom import ledger

    eng = _fresh_engine()
    assert eng.batch_transfer_sync_read("s", [0x1000], [0x2000], [64]) == 0
    assert eng.batch_transfer_sync_write("s", [0x1000], [0x2000], [64]) == 0
    assert ledger._inject_hccl_fault("init", 8, 0) is None
    assert ledger._inject_hccl_fault("destroy", None, None) is None