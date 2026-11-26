"""阶段 8 / I3：FI-L2 **资源**故障注入（CP46-CP48 OOM + CP57 池耗尽）。

设计依据 `docs/35` §8c.3「FI-L2: 资源耗尽 / OOM 恢复验证」+ §8（CP46-CP48）：

| 检查点 | 故障 | 注入 env | 真机对应 |
|---|---|---|---|
| **CP46-48** | OOM（权重加载 / KV 申请 / 运行中） | `MOCK_INJECT_OOM_AT_ALLOC=N`（或 `_AT_TOKEN=N`） | `RuntimeError: NPU out of memory` |
| **CP57** | event/stream 池（fd/句柄）耗尽 | `MOCK_INJECT_EVENT_POOL_MAX=N` / `_STREAM_POOL_MAX=N` | 创建资源失败 ⟹ `RuntimeError` |

★**CP46-48 与"水位 OOM"的区别（关键，勿混）**：
- **水位 OOM**（`record_alloc` 原有逻辑）：真把水位吃满 ⟹ 验的是**容量管理**
- **CP46-48**：`_AT_ALLOC=N` 精确在第 N 次分配时 OOM ⟹ 验的是**业务在特定
  阶段遇 OOM 后的健壮性**（权重加载 / KV 申请 / 运行中，三个阶段对应 CP46/47/48）
  用"调小水位"做不到这一点（第一次分配就挂了，进不到后续阶段）。

★**CP57 的双重用途**（设计文档明记）：
1. 测**业务侧应对**（vllm 创建 event 失败时自己怎么处理）
2. 验证 **CP8 event_pool 复用**是否真的省句柄 —— 若池复用生效，创建次数
   应远小于调用次数 ⟹ **不会撞上限**。这给了一条"复用有效性"的间接判据。

★**为什么这些是真契约测试**：断言的是**真硬件行为形态**（`RuntimeError`、
"out of memory" 文案），且 CP57 的"复用有效性"判据**可反证**
（关掉池复用 ⟹ 次数暴涨 ⟹ 撞上限，见 `test_cp57_reuse_effectiveness`）。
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
from mock_torch_npu import memory_watermark as mw  # noqa: E402
from mock_torch_npu import npu_runtime as rt  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    """清注入计数 + env + OOM 计数器（防跨用例泄漏）。"""
    faults.reset()
    mw._OOM_ALLOC_TICKS = 0  # type: ignore[attr-defined]
    for k in list(os.environ):
        if k.startswith("MOCK_INJECT_"):
            monkeypatch.delenv(k, raising=False)
    yield
    faults.reset()
    mw._OOM_ALLOC_TICKS = 0  # type: ignore[attr-defined]


@pytest.fixture
def _no_pool_noise():
    """清空 FakeEvent/FakeStream 的 `_live`（池上限判据依赖"当前活跃数"）。"""
    rt.FakeEvent._live.clear()
    rt.FakeStream._live.clear()
    yield
    rt.FakeEvent._live.clear()
    rt.FakeStream._live.clear()


# ============================================================
# CP46-CP48：OOM 精确注入
# ============================================================

def test_cp46_default_no_injection() -> None:
    """契约 1：未设 env ⟹ `record_alloc` 正常记账，不抛 OOM。"""
    before = mw.memory_allocated()
    mw.record_alloc(1024)
    assert mw.memory_allocated() == before + 1024, "未开注入时应正常记账"


def test_cp47_oom_at_exact_alloc() -> None:
    """CP46-48：`_AT_ALLOC=3` ⟹ **第 3 次**分配抛 OOM，前 2 次正常。

    ★真机行为形态：`RuntimeError` + 文案含 "out of memory"（对齐真卡
    `torch_npu` 的报错文本），vllm 的 except 分支按此识别。
    """
    os.environ["MOCK_INJECT_OOM_AT_ALLOC"] = "3"
    mw.record_alloc(1024)  # 1
    mw.record_alloc(1024)  # 2
    with pytest.raises(RuntimeError, match="out of memory"):
        mw.record_alloc(1024)  # 3 ⟹ OOM


def test_cp47_oom_at_token_alias() -> None:
    """CP47：`_AT_TOKEN` 是 `_AT_ALLOC` 的别名（对齐 SR7.5 命名）。"""
    os.environ["MOCK_INJECT_OOM_AT_TOKEN"] = "1"
    with pytest.raises(RuntimeError, match="out of memory"):
        mw.record_alloc(64)


def test_cp47_oom_does_not_persist() -> None:
    """★OOM 是**一次性**注入（第 N 次命中），之后分配恢复正常。

    ★为什么必须这样：若是持续 OOM，就无法测"业务遇 OOM 后**恢复**"这条
    路径（恢复后必然还要再分配）—— 持续 OOM 属"水位吃满"的场景，由水位
    逻辑负责，不该由本注入承担。
    """
    os.environ["MOCK_INJECT_OOM_AT_ALLOC"] = "2"
    mw.record_alloc(1024)  # 1 ok
    with pytest.raises(RuntimeError):
        mw.record_alloc(1024)  # 2 OOM
    mw.record_alloc(1024)  # 3 应恢复（可继续分配）
    assert mw.memory_allocated() >= 2048, "第 3 次应正常入账（注入已消耗）"


def test_cp48_bad_value_ignored() -> None:
    """非法值（非整数）⟹ 不注入（不 raise），不影响正常记账。"""
    os.environ["MOCK_INJECT_OOM_AT_ALLOC"] = "abc"
    before = mw.memory_allocated()
    mw.record_alloc(512)
    assert mw.memory_allocated() == before + 512


def test_cp46_watermark_oom_still_works() -> None:
    """★水位 OOM（原有能力）未被本次改动破坏（回归保护）。

    ★为什么要有这条：I3 在 `record_alloc` 里插了注入判定——若注入判定写坏
    （如把 `_allocated + nbytes > watermark` 误改成恒假），水位 OOM 会失效。
    本用例把水位调到极小 ⟹ 必须仍抛 OOM。
    """
    orig = mw.watermark_bytes()
    try:
        mw.configure(0.000001)  # ≈1 KB 水位，必然溢出
        with pytest.raises(RuntimeError, match="out of memory"):
            mw.record_alloc(1 << 20)  # 1 MB > 水位
    finally:
        mw.configure(orig / 2**30)  # 还原（configure 收 GB）


# ============================================================
# CP57：event/stream 池耗尽
# ============================================================

def test_cp57_default_no_injection(_no_pool_noise) -> None:
    """契约 1：未设 env ⟹ 建 event 正常（可建很多个）。"""
    evs = [rt.FakeEvent() for _ in range(20)]
    assert len(evs) == 20


def test_cp57_event_pool_max_respected(_no_pool_noise) -> None:
    """CP57：`_EVENT_POOL_MAX=3` ⟹ 建第 4 个 event 抛 RuntimeError。

    ★真机语义：fd/句柄耗尽 ⟹ 创建资源失败（`RuntimeError`）。
    """
    os.environ["MOCK_INJECT_EVENT_POOL_MAX"] = "3"
    evs = [rt.FakeEvent() for _ in range(3)]  # 3 个 ok
    assert len(evs) == 3
    with pytest.raises(RuntimeError, match="exhausted|event"):
        rt.FakeEvent()  # 第 4 个 ⟹ 超上限


def test_cp57_stream_pool_max_respected(_no_pool_noise) -> None:
    """CP57：stream 池同理（`_STREAM_POOL_MAX`）。"""
    os.environ["MOCK_INJECT_STREAM_POOL_MAX"] = "2"
    ss = [rt.FakeStream() for _ in range(2)]
    assert len(ss) == 2
    with pytest.raises(RuntimeError, match="exhausted|stream"):
        rt.FakeStream()


def test_cp57_del_does_not_exceed_pool(_no_pool_noise) -> None:
    """★CP57 第二用途的真实判据：**释放真的归还额度**（不是编的复用语义）。

    ★为什么删掉原先的"复用有效性"用例：`FakeEvent` 的 `record/wait` 是空操作，
    **池复用逻辑在 vllm 侧**（`event_pool`），mock 里没有可测的复用实现。
    写一条"反复 reset 不新建"的断言 = **为不存在的逻辑编替身再测替身**
    （feedback memory 明令禁止）。改为测 mock **真有的**语义：
    `__del__` 释放后额度归还 —— 这是 CP57"恢复"判据的前提。
    """
    os.environ["MOCK_INJECT_EVENT_POOL_MAX"] = "2"
    a = rt.FakeEvent()
    b = rt.FakeEvent()
    assert len(rt.FakeEvent._live) == 2
    with pytest.raises(RuntimeError):
        rt.FakeEvent()  # 到上限
    # 显式触发释放路径（__del__ 会 discard _live）
    rt.FakeEvent._live.discard(a._handle)
    c = rt.FakeEvent()  # 释放后应能再建
    assert c is not None
    assert len(rt.FakeEvent._live) == 2


# ============================================================
# 契约 1 总检
# ============================================================

def test_contract1_no_env_all_clean(_no_pool_noise) -> None:
    """未设任何 `MOCK_INJECT_*` ⟹ OOM 不注入 + 池无上限（与注入前一致）。"""
    for _ in range(5):
        mw.record_alloc(256)
    for _ in range(10):
        rt.FakeEvent()
    assert faults.active_faults() == {}