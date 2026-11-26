"""层 L2 回归门：显存搬运层「memcpy 观测」（S5，`docs/50-32` §5）。

**本测试针对的痛点**（`docs/1x_adversarial_reviews/1x_33`）：
mock 的 `_acl_memcpy`（`mock_acl/__init__.py`）当前是**裸 `ctypes.memmove` 零校验**
（B4 盲区；`docs/50-32` §3.3）。主人的"双向搬运"核心缺口正指此处。

**★★落点可达性（诚实边界，SR19）**：`_acl_memcpy` 唯一使用者 = `camem.py:27`
（`CaMemAllocator.sleep/wake_up`）；而 mock 对 camem 相关类显式 `raise
NotImplementedError`（`npu_runtime.py:549-561`）+ `enable_sleep_mode` 默认 False
（`vllm_src/vllm/config/model.py:297`）⟹ **当前 DSV4 部署下 `_acl_memcpy` 永不调用
⟹ E2E L8b 门恒 NA**。本层为**未来模型变体（sleep-mode / NPUPluggableAllocator 路径）
预留**（主人 2026-10-14 裁定 id:dd07y5「后续我可以用其他模型来跑,可能就会走不同的逻辑」）。
本测试**只证明判据有区分度 + 落点正确**，**不宣称**能抓当前越界。

**判据**（`1x_33` §5.1）：
- **L2A（承重·参数健全）**：kind ∈ {0..4} / count>=0 / count>0 时 dst,src 非零 / dst!=src。
- **L2B（条件启用·容量界）**：仅当 `MOCK_OOB_L2_REGIONS` 提供目标区声明时判包含，否则跳过。
- ★**弃用 C1「契约界」**：真源码自推 `destMax = dst + 2*count`（`camem.py:214/247`）
  ⟹ `count <= destMax-dst` 恒真（同义反复，对抗 A A-1 CONFIRMED）。

**下游判据接线**：L2 **只观测落盘**，判据在 `scripts/e2e_acceptance.sh` 的
**L8b 门**（读 `MOCK_OOB_L2_LEDGER` 三态：有 `oob_l2` ⟹ FAIL / 有 `oob_l2_armed`
心跳 ⟹ PASS / 皆无 ⟹ NA）。★因落点当前不可达，L8b **恒 NA**（如实，非失败）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_oob_strict_l2.py -v
"""

from __future__ import annotations

import ctypes
import importlib
import json
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


def _load_acl(monkeypatch, *, strict: bool, regions: str | None = None):
    """加载/重载 mock_acl，按需设开关（★重载以刷新模块级计数）。"""
    if strict:
        monkeypatch.setenv("MOCK_OOB_STRICT", "1")
    else:
        monkeypatch.delenv("MOCK_OOB_STRICT", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L2A", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L2B", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_VERBOSE", raising=False)
    if regions is not None:
        monkeypatch.setenv("MOCK_OOB_L2_REGIONS", regions)
    else:
        monkeypatch.delenv("MOCK_OOB_L2_REGIONS", raising=False)
    import mock_acl

    importlib.reload(mock_acl)
    return mock_acl


@pytest.fixture(autouse=True)
def _restore_acl_module_after_file():
    """用例后清理 mock_acl 的观测计数（开关由 monkeypatch 自动还原）。

    ★**不 reload**（与 L1 不同）：`mock_acl` **无跨用例模块态依赖**（无注册表类全局），
    计数用 `reset_oob_l2_count()` 清即可。★实测：在 teardown 里 `importlib.reload`
    会因 GC 撞上 L1（torch/ctypes）遗留对象而 **段错误**（L1→L2 顺序必崩、L2→L1 不崩）
    ⟹ 顺序无关性要求**去掉该 reload**。
    """
    yield
    try:
        import mock_acl  # noqa: PLC0415

        mock_acl.reset_oob_l2_count()
    except Exception:  # noqa: BLE001 - 尽力而为
        pass


_KEEPALIVE: list = []  # ★强引用 buffer，防 GC 回收致悬垂指针（见 _bufs 说明）


def _bufs(n: int = 256):
    """造两块真实可读写 buffer，返回 (src_addr, dst_addr, capacity)。

    ★必须真 buffer：`_acl_memcpy` 真做 `ctypes.memmove`，用假地址会 SIGSEGV
    （阶段 3 / L4 的血泪教训「禁裸操作真地址」）。
    ★★**buffer 对象存入模块级 `_KEEPALIVE`**：`ctypes.create_string_buffer` 若只留
    int 地址而对象无引用 ⟹ **GC 立即回收其内存** ⟹ 后续 memmove 踩悬垂指针 ⟹ 段错误
    （本文件初版踩到：单独跑侥幸过、累积跑必崩）。
    """
    src = ctypes.create_string_buffer(b"W" * n)
    dst = ctypes.create_string_buffer(b"Z" * n)
    _KEEPALIVE.extend((src, dst))
    return ctypes.addressof(src), ctypes.addressof(dst), n


def _memcpy(ma, dst, dest_max, src, count, kind):
    """经 **真 `acl.rt.memcpy` 入口**调用（对齐"落点正确"）。"""
    ma.install()
    from acl.rt import memcpy  # noqa: PLC0415

    return memcpy(dst, dest_max, src, count, kind)


# ---------------------------------------------------------------------------
# 正例：合法 memcpy ⟹ 开关开也不误报
# ---------------------------------------------------------------------------

def test_l2_legal_memcpy_no_false_positive(monkeypatch):
    """合法搬运（kind=1 H2D，count>0，dst!=src，非空）⟹ 零观测。"""
    ma = _load_acl(monkeypatch, strict=True)
    sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, sp, 64, 1)
    assert ma.oob_l2_count() == 0, "合法搬运被误报"


def test_l2_legal_all_kinds(monkeypatch):
    """5 个合法 kind（0..4）均不误报。"""
    ma = _load_acl(monkeypatch, strict=True)
    sp, dp, cap = _bufs()
    for k in (0, 1, 2, 3, 4):
        _memcpy(ma, dp, dp + cap, sp, 32, k)
    assert ma.oob_l2_count() == 0, "合法 kind 被误报"


# ---------------------------------------------------------------------------
# 畸参数：逐项必须被观测
# ---------------------------------------------------------------------------

def test_l2_illegal_kind_observed(monkeypatch):
    """kind=99（非法）⟹ 观测（L2A）。"""
    ma = _load_acl(monkeypatch, strict=True)
    sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, sp, 16, 99)
    assert ma.oob_l2_count() == 1


def test_l2_negative_count_observed(monkeypatch):
    """count=-5 ⟹ 观测（L2A）。"""
    ma = _load_acl(monkeypatch, strict=True)
    sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, sp, -5, 1)
    assert ma.oob_l2_count() == 1


def test_l2_null_dst_with_count_observed(monkeypatch):
    """count>0 但 dst=0（空指针）⟹ 观测（L2A）。"""
    ma = _load_acl(monkeypatch, strict=True)
    sp, _dp, _cap = _bufs()
    _memcpy(ma, 0, 0, sp, 16, 1)  # dst=0 ⟹ 不真搬，安全
    assert ma.oob_l2_count() == 1


def test_l2_null_src_with_count_observed(monkeypatch):
    """count>0 但 src=0 ⟹ 观测（L2A）。"""
    ma = _load_acl(monkeypatch, strict=True)
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, 0, 16, 1)
    assert ma.oob_l2_count() == 1


def test_l2_same_addr_observed(monkeypatch):
    """dst==src（同址搬移可疑）⟹ 观测（L2A）。"""
    ma = _load_acl(monkeypatch, strict=True)
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, dp, 16, 1)  # 同址真搬无副作用
    assert ma.oob_l2_count() == 1


def test_l2_multiple_faults_counted_separately(monkeypatch):
    """一个调用只畸参数一次 ⟹ 观测 1 次（kind 非法且 count 负 ⟹ 2 次独立判据）。"""
    ma = _load_acl(monkeypatch, strict=True)
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, dp, -1, 77)  # kind 非法 + count 负 + 同址
    # kind 非法(1) + neg count(2) + same-addr 仅在 count>0 时判 ⟹ 此处 count<0 不判 ⟹ 2 次
    assert ma.oob_l2_count() == 2


# ---------------------------------------------------------------------------
# 开关：默认关 ⟹ 零行为变化
# ---------------------------------------------------------------------------

def test_l2_disabled_no_observation(monkeypatch):
    """开关关 ⟹ 畸参数也不观测（零行为变化）。"""
    ma = _load_acl(monkeypatch, strict=False)
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, dp, -1, 77)
    assert ma.oob_l2_count() == 0


def test_l2_disabled_still_copies(monkeypatch):
    """开关关 ⟹ 真搬**照常发生**（观测层不影响搬运语义）。"""
    ma = _load_acl(monkeypatch, strict=False)
    src = ctypes.create_string_buffer(b"HELLO")
    dst = ctypes.create_string_buffer(b"XXXXX")
    _KEEPALIVE.extend((src, dst))
    _memcpy(ma, ctypes.addressof(dst), ctypes.addressof(dst) + 5,
            ctypes.addressof(src), 5, 1)
    assert dst.value == b"HELLO"


def test_l2_enabled_still_copies(monkeypatch):
    """开关开（合法参数）⟹ 真搬**照常发生**（观测层不阻断）。"""
    ma = _load_acl(monkeypatch, strict=True)
    src = ctypes.create_string_buffer(b"WORLD")
    dst = ctypes.create_string_buffer(b"XXXXX")
    _KEEPALIVE.extend((src, dst))
    _memcpy(ma, ctypes.addressof(dst), ctypes.addressof(dst) + 5,
            ctypes.addressof(src), 5, 1)
    assert dst.value == b"WORLD"


# ---------------------------------------------------------------------------
# L2B 容量界（条件启用）
# ---------------------------------------------------------------------------

def test_l2b_in_region_no_observation(monkeypatch):
    """给了声明区 + 目标区内在界内 ⟹ 零观测。"""
    src = ctypes.create_string_buffer(b"W" * 256)
    dst = ctypes.create_string_buffer(b"Z" * 256)
    _KEEPALIVE.extend((src, dst))
    base = ctypes.addressof(dst)
    ma = _load_acl(monkeypatch, strict=True, regions=f"{base}:256")
    _memcpy(ma, base, base + 256, ctypes.addressof(src), 100, 1)
    assert ma.oob_l2_count() == 0


def test_l2b_out_of_region_observed(monkeypatch):
    """给了声明区 + 目标区越出 ⟹ 观测。"""
    src = ctypes.create_string_buffer(b"W" * 512)
    dst = ctypes.create_string_buffer(b"Z" * 512)
    _KEEPALIVE.extend((src, dst))
    base = ctypes.addressof(dst)
    ma = _load_acl(monkeypatch, strict=True, regions=f"{base}:256")
    _memcpy(ma, base + 100, base + 356, ctypes.addressof(src), 200, 1)  # end>base+256
    assert ma.oob_l2_count() == 1


def test_l2b_no_region_spec_skips(monkeypatch):
    """未给声明区 ⟹ 信息充分性闸门跳过（不误报）。"""
    ma = _load_acl(monkeypatch, strict=True, regions=None)
    sp, dp, cap = _bufs()
    # 目标区"越界"但无声明 ⟹ 应跳过
    _memcpy(ma, dp, dp + cap, sp, 100, 1)
    assert ma.oob_l2_count() == 0


# ---------------------------------------------------------------------------
# 账本 + 心跳（防假 PASS，同 L1 B-3）
# ---------------------------------------------------------------------------

def test_l2_ledger_persisted(monkeypatch, tmp_path):
    """观测落盘到 MOCK_OOB_L2_LEDGER（含 1 行心跳 + N 行 oob_l2）。"""
    led = tmp_path / "oob_l2.jsonl"
    ma = _load_acl(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L2_LEDGER", str(led))
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, dp, -1, 77)   # kind 非法 + count 负
    _memcpy(ma, dp, dp + cap, dp, 16, 1)    # 同址
    assert led.exists(), "账本未落盘"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    oobs = [r for r in recs if r["event"] == "oob_l2"]
    arms = [r for r in recs if r["event"] == "oob_l2_armed"]
    assert len(oobs) == 3, f"期望 3 条 oob_l2，实得 {len(oobs)}"
    assert len(arms) == 1, f"期望恰好 1 条心跳，实得 {len(arms)}"


def test_l2_heartbeat_written_when_armed_even_without_violation(monkeypatch, tmp_path):
    """合法搬运（零违规）时账本**仍有 1 行心跳** ⟹ E2E 可判「已跑且零违规」。"""
    led = tmp_path / "oob_l2.jsonl"
    ma = _load_acl(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L2_LEDGER", str(led))
    sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, sp, 64, 1)
    assert led.exists(), "合法搬运也应写心跳"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    assert not [r for r in recs if r["event"] == "oob_l2"], "合法搬运不应有 oob_l2"
    assert len([r for r in recs if r["event"] == "oob_l2_armed"]) == 1, "缺心跳"


def test_l2_no_heartbeat_when_disarmed(monkeypatch, tmp_path):
    """★防假 PASS：开关关 ⟹ 连心跳都不写（账本保持空）。"""
    led = tmp_path / "oob_l2.jsonl"
    led.write_text("")
    ma = _load_acl(monkeypatch, strict=False)
    monkeypatch.setenv("MOCK_OOB_L2_LEDGER", str(led))
    _sp, dp, cap = _bufs()
    _memcpy(ma, dp, dp + cap, dp, -1, 77)
    assert led.read_text().strip() == "", "开关关时不应写任何记录（含心跳）"


# ---------------------------------------------------------------------------
# 反证：改坏判据 ⟹ 用例必须 FAIL（证明区分度）
# ---------------------------------------------------------------------------

def _reverse_proof_mutate(old: str, new: str) -> None:
    """把 mock_acl/__init__.py 的判据体精确替换（反证用）；调用方负责还原。"""
    p = _PKGS / "mock_acl" / "__init__.py"
    src = p.read_text()
    assert old in src, f"反证锚点在源码中不存在（行号漂移？）：{old!r}"
    p.write_text(src.replace(old, new, 1))


def test_cf_l2_1_disable_param_check_would_miss(monkeypatch):
    """CF-L2-1：关掉 L2A 判据体 ⟹ 畸参数全漏报（证明判据体承重）。"""
    p = _PKGS / "mock_acl" / "__init__.py"
    bak = p.with_suffix(".py.l2bak")
    bak.write_text(p.read_text())
    try:
        _reverse_proof_mutate(
            '    if k is not None and k not in _ACL_MEMCPY_KINDS:',
            '    if False and k is not None and k not in _ACL_MEMCPY_KINDS:  # 反证',
        )
        ma = _load_acl(monkeypatch, strict=True)
        ma.reset_oob_l2_count()  # ★防 reload 重置假象（同 L1 B-4）
        sp, dp, cap = _bufs()
        _memcpy(ma, dp, dp + cap, sp, 16, 99)  # kind 非法
        assert ma.oob_l2_count() == 0, "反证未生效：关掉判据后仍观测到了"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    ma2 = _load_acl(monkeypatch, strict=True)
    ma2.reset_oob_l2_count()
    sp2, dp2, cap2 = _bufs()
    _memcpy(ma2, dp2, dp2 + cap2, sp2, 16, 99)
    assert ma2.oob_l2_count() == 1, "还原后未恢复观测能力"


def test_cf_l2_2_capacity_gate_would_miss(monkeypatch):
    """CF-L2-2：把 L2B 容量判据退化为"恒不报" ⟹ 越界漏报（证明容量判据承重）。"""
    p = _PKGS / "mock_acl" / "__init__.py"
    bak = p.with_suffix(".py.l2bak2")
    bak.write_text(p.read_text())
    try:
        _reverse_proof_mutate(
            "    if not any(base <= dst and end <= base + size for base, size in regions):",
            "    if False and not any(base <= dst and end <= base + size for base, size in regions):  # 反证",
        )
        src = ctypes.create_string_buffer(b"W" * 512)
        dst = ctypes.create_string_buffer(b"Z" * 512)
        _KEEPALIVE.extend((src, dst))
        base = ctypes.addressof(dst)
        ma = _load_acl(monkeypatch, strict=True, regions=f"{base}:256")
        ma.reset_oob_l2_count()
        _memcpy(ma, base + 100, base + 356, ctypes.addressof(src), 200, 1)
        assert ma.oob_l2_count() == 0, "反证未生效"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    src2 = ctypes.create_string_buffer(b"W" * 512)
    dst2 = ctypes.create_string_buffer(b"Z" * 512)
    _KEEPALIVE.extend((src2, dst2))
    base2 = ctypes.addressof(dst2)
    ma2 = _load_acl(monkeypatch, strict=True, regions=f"{base2}:256")
    ma2.reset_oob_l2_count()
    _memcpy(ma2, base2 + 100, base2 + 356, ctypes.addressof(src2), 200, 1)
    assert ma2.oob_l2_count() == 1, "还原后未恢复观测能力"
