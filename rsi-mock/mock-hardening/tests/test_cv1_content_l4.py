"""P0-1 / L4：**KV 真搬的字节内容正确性**（CV1「内容一致」判据）回归门。

## ★档1（2026-10-26 主人裁定）把内容层降级为**可选**，本测试同步更新

主人裁定：**不怀疑 CPU/内存搬运执行错误**（host memcpy 不会错 —— 逐字节比对
验证的是 mock 自家搬运 = SR19 mock-verify-mock 违规），且 KV 半记账（empty，
物理稀疏）下内容比对 0==0 无意义。⟹ CV1-**内容**（字节）比对**默认关闭**
（`MOCK_KV_CONTENT_CHECK` 未设/0），L4 默认判据 = **传输参数/动作零违例**
（cv1_move 长度 / CV2 身份 / CV4b 地址 / F3 契约，由 F3 链 + `_do_move` 可寻址门覆盖）。

真 vllm KV 风险由 F3 / CV2a / CV4b / CV7 / L1~L3 承担；本测试保留内容判据的
**能力**（单测层 + `MOCK_KV_CONTENT_CHECK=1` opt-in 恢复），并验证档1 降级生效。

## 真契约锚点（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）

1. **搬的是真字节**：`fake_engine._do_move` 的 `dst_shm.buf[:n] = src_bytes`
   与 `_import_from_shm` 的 `buf[:n] = bytes(shm.buf[:n])` 是**真 memcpy**
   （主人 2026-09-18 裁定「真搬」，档1 保留）。
2. **两端物理页独立**：`_shm_name_for(ptr, size)` 让**同地址**跨进程算出**同名**
   shm ⟹ P 端 export、D 端 import 走同一物理页（真跨进程语义）。
3. **信息不足不误报**：拿不到 buffer / 未真写 dst ⟹ **跳过**（不猜），
   与 CV2/CV4b 的"信息充分性闸门"同原则。

## 反证（证明测试有区分度）

- **CF-C1**：把 `_import_from_shm` 的 memcpy 写坏 1 字节，**opt-in 下**
  （`MOCK_KV_CONTENT_CHECK=1`）⟹ 内容用例 **FAIL**（能力保留）。
- **CF-C1b（★档1 新增）**：同一写坏，**默认档1**（开关未设）⟹ **静默通过**
  （内容层降级生效，不误报字节）。
- **CF-C2**：卸载内容校验器（`reset_content_validator()`）+ opt-in ⟹ 同一错
  **静默通过**，证明 raises 确实来自 CV1-内容挂点。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_cv1_content_l4.py -v
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
if str(_PKGS) not in sys.path:
    sys.path.insert(0, str(_PKGS))

import mock_mooncake.contract as contract  # noqa: E402
from mock_mooncake import fake_engine as fe  # noqa: E402
from hardening import (  # noqa: E402
    ValidationError,
    content_digest,
    cv1_content,
    get_violations,
    install,
    reset_violations,
)


def _silence_other_validators() -> None:
    """把 CV1/CV2/CV3/CV4b 置回占位 —— **隔离**内容判据，避免被别层先拦。

    ★为什么需要：`on_transfer` 里 CV1/CV2 先于内容判据被调用，
    本测试要验的是**内容判据自身**的区分度（否则测的是别层）。
    """
    contract.install_validators(
        cv1_move=lambda *a, **k: True,
        cv2_identity=lambda *a, **k: True,
        cv3_order=lambda *a, **k: True,
        cv4_addressing=lambda *a, **k: True,
    )


@pytest.fixture(autouse=True)
def _setup():
    """★隔离：本文件会把 CV1/CV2/CV3/CV4b 临时换成 no-op 以隔离内容判据。

    ★★**必须还原**（实测踩坑）：`contract._VALIDATORS` 是**模块级全局**，
    若不还原，no-op lambda 会**泄漏到后续测试文件** ⟹ 阶段 3 的
    `test_s3_4_contract_violation_raises_explicitly` 等"期望 CV1 raise"
    的用例会 **DID NOT RAISE** 而假失败（实测：全量跑 2 FAIL，单独跑全绿）。
    ⟹ 保存原表，teardown 逐项还原。
    """
    install()  # 装真校验器（含内容挂点）
    saved = dict(contract._VALIDATORS)  # ★保存原四元素
    _silence_other_validators()
    reset_violations()
    try:
        contract.reset()
    except Exception:  # noqa: BLE001 - 无该 API 时跳过（不影响判据）
        pass
    yield
    # ★还原全局状态（防跨文件污染）+ 卸载内容挂点
    contract._VALIDATORS.update(saved)
    contract.reset_content_validator()
    reset_violations()


# ============================================================
# 单元层：cv1_content 的判据语义
# ============================================================

def test_l4_content_digest_equal_passes() -> None:
    """契约：源/目标指纹一致 ⟹ 放行。"""
    d = content_digest(b"hello")
    assert cv1_content(expected_digest=d, actual_digest=d) is True


def test_l4_content_digest_diff_raises() -> None:
    """★核心判据：指纹不一致 ⟹ raise（静默数据错位）。"""
    with pytest.raises(ValidationError, match="内容不一致"):
        cv1_content(expected_digest=content_digest(b"A" * 64),
                    actual_digest=content_digest(b"B" * 64))


def test_l4_content_single_byte_diff_raises() -> None:
    """★★粒度判据：**仅 1 字节**不同也必须被抓（这是"逐字节"的意义）。

    ★为什么单列一条：SR18 的定位是"抓**静默**错误"——抽样比对会漏掉
    "仅少数字节错"的情形 ⟹ 必须逐字节/哈希全量比对。
    """
    a = bytearray(b"A" * 4096)
    b = bytearray(b"A" * 4096)
    b[2048] = ord("Z")  # 只坏中间 1 字节
    with pytest.raises(ValidationError, match="内容不一致"):
        cv1_content(expected_digest=content_digest(a),
                    actual_digest=content_digest(b))


def test_l4_content_bytes_form_reports_first_diff() -> None:
    """直传形态：报告应含**首个差异偏移**（诊断质量，非只报"不等"）。

    ★对齐 feedback：「诊断质量 bug 须断言报告文本」。
    """
    with pytest.raises(ValidationError) as ei:
        cv1_content(src_bytes=b"hello", dst_bytes=b"hellX")
    msg = str(ei.value)
    assert "偏移 4" in msg, f"报告应含首个差异偏移：{msg}"


def test_l4_content_insufficient_info_skips() -> None:
    """契约：信息不足（半/全缺）⟹ 放行，**不猜不误报**。"""
    assert cv1_content() is True
    assert cv1_content(expected_digest="aa") is True
    assert cv1_content(actual_digest="aa") is True
    assert cv1_content(src_bytes=b"x") is True
    assert cv1_content(src_bytes=b"x", dst_bytes=None) is True


def test_l4_content_identical_bytes_form_passes() -> None:
    """直传形态：内容相同 ⟹ 放行。"""
    assert cv1_content(src_bytes=b"A" * 100, dst_bytes=b"A" * 100) is True


def test_l4_content_batch_form_pairs() -> None:
    """批量形态：逐对比，任一对不同即 raise（报告带序号）。"""
    pairs = [(b"a" * 8, b"a" * 8), (b"b" * 8, b"c" * 8)]
    with pytest.raises(ValidationError) as ei:
        cv1_content(pairs=pairs)
    assert "第 1 对" in str(ei.value), f"批量报告应含序号：{ei.value}"


# ============================================================
# ★端到端：真跨引擎（模拟 P/D 两进程）真搬 ⟹ 内容一致
# ============================================================

def _two_engine_setup(src_pat: bytes, dst_pat: bytes):
    """建 P / D 两个引擎（模拟两进程），各自注册（真跨进程 shm 共享）。"""
    src_obj = bytearray(src_pat * 4096)
    dst_obj = bytearray(dst_pat * 4096)
    P = fe.MockTransferEngine()
    D = fe.MockTransferEngine()
    P.register_memory(0x1000_0000, 4096, stride=4096, block_len=4096, obj=src_obj)
    D.register_memory(0x2000_0000, 4096, stride=4096, block_len=4096, obj=dst_obj)
    return P, D, src_obj, dst_obj


def test_l4_e2e_cross_engine_move_content_matches() -> None:
    """★★端到端：P 端 export ⟹ D 端 import ⟹ **搬过去的字节 == 源字节**。

    这是 L4 的核心用例：此前**从未**有任何测试比对过搬移内容，
    只断言过"搬了 N 笔"。
    """
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    # P 端推（导出到 shm）
    assert P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000],
                                       [4096]) == 0
    # D 端拉（从 shm 真搬进本地 dst）
    reset_violations()
    assert D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000],
                                      [4096]) == 0
    # ★内容断言（L4）：目标 == 源，且**零违例**
    assert bytes(dst_obj[:8]) == b"A" * 8, "搬过去的字节应等于源字节"
    assert get_violations() == [], f"内容一致却报违例：{get_violations()}"


def test_l4_e2e_corrupted_source_is_faithfully_transferred() -> None:
    """★边界语义：源内容被改后用**同一份**搬 ⟹ 不报（搬移本身没错）。

    ★为什么必须单列这条（防"判据过宽"的误报）：内容判据验的是
    "**搬移过程**有没有把字节搞错"，**不是**"源数据本身对不对"。
    若源端内容错（上游 KV 写入错），搬移忠实传递是**正确行为**，
    此时报"搬移内容不一致"就是**假阳性**。
    ⟹ 本用例固定该语义，防后续把判据改成"比对预期快照"这类过宽形态。
    """
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000], [4096])
    # ★篡改 D 端看到的"源"（shm 中转区）—— 使源与目标预期不符
    shm, _size = D._resolve_shm(0x1000_0000)
    assert shm is not None
    shm.buf[100] = ord("Z")  # 单个字节被"搬错"
    # D 端拉：现在 dst 会被写成含 Z 的版本；但**源**（dst 读到的 src_shm）
    # 也是含 Z 的版本 ⟹ 二者一致，内容判据**不报**（正确！因为搬没出错）。
    reset_violations()
    assert D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000],
                                      [4096]) == 0
    assert get_violations() == [], "源=目标时不该报（搬移本身没错）"


def test_l4_e2e_optin_content_check_still_caught(monkeypatch) -> None:
    """★★端到端核心反证（★档1 下 opt-in 恢复）：D 端 import 写坏 1 字节
    ⟹ `MOCK_KV_CONTENT_CHECK=1` 时 CV1-内容必报。

    ★这是"搬了但搬错"的**真静默错位**形态 —— 长度对、内容错。
    ★反证手段改的是**真实现**（`_import_from_shm` 的 memcpy 落点），
    不是改 mock 的判据（改判据只证明测试在看 mock）。
    ★档1：内容比对默认禁用，本用例显式打开开关，证明**能力保留**。
    """
    monkeypatch.setenv("MOCK_KV_CONTENT_CHECK", "1")  # ★opt-in 恢复内容比对
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000], [4096])

    orig_import = fe.MockTransferEngine._import_from_shm

    def corrupted_import(self, dst_ptr, size, shm, obj=None):
        orig_import(self, dst_ptr, size, shm, obj)
        buf = self._buf_of(dst_ptr, obj)
        if buf is not None and len(buf) > 50:
            buf[50] = ord("Z")  # ★模拟硬件把 1 个字节搬错位置

    monkeypatch.setattr(fe.MockTransferEngine, "_import_from_shm",
                        corrupted_import)
    reset_violations()
    with pytest.raises(ValidationError, match="内容不一致"):
        D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000], [4096])


def test_l4_e2e_default_downgrades_content_byte_check(monkeypatch) -> None:
    """★档1 关键语义：默认（`MOCK_KV_CONTENT_CHECK` 未设）下同一"写坏字节"
    **静默通过** —— 内容层已降级为可选。

    ★为什么不误报：主人裁定不怀疑 CPU/内存搬运执行错误 + KV 半记账物理稀疏 ⟹
    字节比对默认不执行。长度/可寻址参数校验（cv1_move / `_do_move` 可寻址门）
    仍负责 L4 的传输参数/动作判据。
    """
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000], [4096])

    orig_import = fe.MockTransferEngine._import_from_shm

    def corrupted_import(self, dst_ptr, size, shm, obj=None):
        orig_import(self, dst_ptr, size, shm, obj)
        buf = self._buf_of(dst_ptr, obj)
        if buf is not None and len(buf) > 50:
            buf[50] = ord("Z")

    monkeypatch.setattr(fe.MockTransferEngine, "_import_from_shm",
                        corrupted_import)
    reset_violations()
    assert D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000],
                                      [4096]) == 0
    assert get_violations() == [], \
        "默认档1 不比对内容字节 ⟹ 写坏但未被内容层误报（参数层不受影响）"


def test_l4_e2e_optin_content_check_uninstalled_slips(monkeypatch) -> None:
    """★反证：`MOCK_KV_CONTENT_CHECK=1` + 卸载内容校验器 ⟹ 同一"写坏字节"
    **静默通过**（证明 raises 确实来自 CV1-内容挂点，非其它层）。"""
    monkeypatch.setenv("MOCK_KV_CONTENT_CHECK", "1")
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000], [4096])

    orig_import = fe.MockTransferEngine._import_from_shm

    def corrupted_import(self, dst_ptr, size, shm, obj=None):
        orig_import(self, dst_ptr, size, shm, obj)
        buf = self._buf_of(dst_ptr, obj)
        if buf is not None and len(buf) > 50:
            buf[50] = ord("Z")

    monkeypatch.setattr(fe.MockTransferEngine, "_import_from_shm",
                        corrupted_import)
    contract.reset_content_validator()  # ★关掉内容校验器
    reset_violations()
    assert D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000],
                                      [4096]) == 0
    assert get_violations() == [], "关掉校验器后应静默通过"


def test_l4_e2e_hash_equality_is_primary_evidence() -> None:
    """★证据口径：用**独立哈希**核对搬移结果（不是读 mock 的判据）。

    ★为什么单列：防止"拿 mock 验 mock 自身"——本用例直接从
    `dst_obj` 计算 sha256 与源比对，**不经过**任何校验器。
    """
    P, D, src_obj, dst_obj = _two_engine_setup(b"A", b"\x00")
    P.batch_transfer_sync_write("s1", [0x1000_0000], [0x2000_0000], [4096])
    D.batch_transfer_sync_read("s1", [0x1000_0000], [0x2000_0000], [4096])
    want = hashlib.sha256(bytes(src_obj[:4096])).hexdigest()
    got = hashlib.sha256(bytes(dst_obj[:4096])).hexdigest()
    assert got == want, "L4：搬移后目标 sha256 必须等于源 sha256"