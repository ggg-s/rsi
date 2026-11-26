"""阶段 5 回归门：校验器层（H1~H5，验收 S5-1~S5-7）。

**本测试针对的痛点**（doc 35 §0.1.1 + doc 50-06）：**P/D 分离场景 KV 乱码**。
乱码不是"崩"，是"能跑通但数据错"——最难查。校验器的任务是把
**硬件侧的静默乱码**转成 **mock 侧的显式失败**。

| 校验器 | 抓什么乱码 | 真源码依据 |
|---|---|---|
| **CV1** `cv1_move` | 短搬/超搬（尾部残留或踩坏邻块） | `mooncake_hybrid_connector.py:695 length = block_len * len(block_id)` |
| **CV2** `cv2_identity` | 层/块**身份错位**（P 端 A 块写到 D 端 B 块） | `:694-696 addr = layer_base + block_id * block_stride` |
| **CV3** `cv3_order` | 时序倒置（wait 未 record 的事件） | `:687-700` 先算地址表再搬运 |
| **CV4** `cv4_ledger` | HCCL 组句柄泄漏（sleep 后未清空） | `sleep_mem_optimized.py:52/60-64` |

**断言的"真契约"（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）**：

1. **真签名**：`mock_mooncake.contract.on_transfer:241-243` 按**位置**调用三个校验器
   ⟹ 本模块的三个函数必须位置参数兼容，否则替换后即 `TypeError`。
2. **真记录格式**：`contract.py:239` 追加的是 `(session_id, n_blocks, total_bytes)`
   ——**没有 kind 字段**。CV3 必须按此真格式判（原实现按 `(kind,...)` 判是**真 bug**，
   正例会被误报，本测试的"正例零违例"用例即是该 bug 的回归门）。
3. **真地址反解**：CV2 的强判据必须能对**裸地址**生效，且层号反解**唯一**
   （实测踩坑：`base1 + 5*stride` 曾被误解成 `(0, 65541)` 而非 `(1, 5)`）。
4. **真独立依据**：CV1 的"应搬字节数"来自 `register_memory(block_len=...)` 的
   **声明值**，**不得**从 `length_list` 反推——否则是同义反复，
   超搬/短搬永远抓不到（实测踩坑，本测试的"超搬必须被抓"用例即回归门）。
5. **反证有效性**：关掉校验器（`set_enabled(False)`）后，**同一违例必须不再 raise**
   ——证明 raise 确实来自校验器，而非别处。
6. **正常路径零违例**：真硬件上 `wait()` 未 record 的事件是**合法阻塞等待**，
   **不得**误报；只有注入（CP54）时才 raise。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage5_validators.py -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


def _grep_real(pattern: str) -> int:
    """真源码归档里搜 pattern 的命中行数（用于"真契约存在性"门控）。"""
    total = 0
    for root in (_REPO / "vllm_ascend_src", _REPO / "vllm_src", _REPO / "lib"):
        if not root.exists():
            continue
        try:
            r = subprocess.run(
                ["grep", "-rn", pattern, str(root)],
                capture_output=True, text=True, timeout=90,
            )
            total += len([ln for ln in r.stdout.splitlines() if ".pyc" not in ln])
        except (OSError, subprocess.SubprocessError):
            continue
    return total


# ★真契约存在性门控（本地无归档时跳过"对照真源码"类断言，不静默放过）
# ★真类名亲验（2026-09-19）：文件叫 `mooncake_hybrid_connector.py`，但类是
#   **`MooncakeConnectorWorker`**（`:1502`），**不是** `MooncakeHybridConnector`
#   （按后者做门控 = 恒 False ⟹ 本机可跑的对照测试被**静默跳过**，已踩坑修正）。
_REAL_HAS_CONNECTOR = _grep_real("class MooncakeConnectorWorker") > 0
_REAL_HAS_STRIDE = _grep_real("block_stride_per_addr") > 0
_REAL_HAS_SLEEP = _grep_real("def sleep") > 0


# ============================================================
# 前置：装 mock + 装真校验器
# ============================================================

@pytest.fixture(scope="module")
def v():
    """装好 mock 与阶段 5 校验器，返回 `hardening` 模块。"""
    import mock_bootstrap

    mock_bootstrap.install(strict=False)
    import hardening

    hardening.install()
    hardening.set_enabled(True)
    return hardening


@pytest.fixture()
def te(v):
    """新建一个干净的传输引擎（每用例独立，防跨用例串味）。"""
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("mock-host", "tcp", "cpu")
    v.reset_violations()
    return eng


# 测试用的真几何量（对齐真源码 `block_stride_per_addr` / `block_len_per_addr`）
_STRIDE = 0x1000
_BLEN = 4096
_L0 = 0x1000_0000
_L1 = 0x2000_0000


def _register_2layers(eng):
    """按真源码 §694-696 的语义注册两层 KV buffer。"""
    for base in (_L0, _L1):
        eng.register_memory(base, _STRIDE * 2048, stride=_STRIDE, block_len=_BLEN)


# ============================================================
# S5-1 / H1：框架本身（真签名兼容 + 真异常类 + 记账）
# ============================================================

def test_s5_1_install_replaces_placeholders(v):
    """★校验器必须**真替换**进阶段 3 的调用链（不是另建一条）。"""
    from mock_mooncake import contract

    for name in ("cv1_move", "cv2_identity", "cv3_order"):
        fn = contract._VALIDATORS[name]
        assert fn.__module__ == "hardening", (
            f"{name} 未被替换为真实现，仍是 {fn.__module__}"
        )


def test_s5_1_validator_signature_matches_real_callsite(v):
    """★真契约：`contract.py:241-243` 按**位置**调用 4/3/2 个参数。

    签名不兼容 ⟹ 替换后每次传输都 `TypeError`。本测试**真跑一次传输**验证。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    _register_2layers(eng)
    # 不 raise 即签名兼容（raise 会以 TypeError 冒出，不是 ValidationError）
    assert eng.batch_transfer_sync_read("s", [_L0 + _STRIDE], [_L0 + _STRIDE], [_BLEN]) == 0


def test_s5_1_validationerror_is_runtimeerror(v):
    """★真源码传输失败路径 raise `RuntimeError`（`mooncake_hybrid_connector.py:712`）
    ⟹ 加严层的 `ValidationError` 必须继承 RuntimeError，否则上层异常分支要改码。

    ★契约变更（加严层独立成仓后）：**不再要求与 mock 侧是同一个类对象**。
    加严层要能在没有 mock 的真机环境里运行，就不能从 mock 包导入异常类。
    跨边界的要求降为「同继承 RuntimeError」——按 `RuntimeError` 捕获的调用方
    对两边都有效；只有显式按 `mock_mooncake.contract.ValidationError` 捕获的
    代码会漏掉，而这类代码只存在于 mock 自身的测试里。
    """
    from mock_mooncake.contract import ValidationError as MockVE

    assert issubclass(v.ValidationError, RuntimeError)
    assert issubclass(MockVE, RuntimeError)
    assert v.ValidationError is not MockVE, (
        "加严层不得复用 mock 的异常类（否则脱离 mock 就跑不起来）"
    )


def test_s5_1_violation_is_recorded_before_raise(v, te):
    """★先记账后 raise：违例证据不因异常抛出而丢失。"""
    _register_2layers(te)
    v.reset_violations()
    with pytest.raises(v.ValidationError):
        te.batch_transfer_sync_read("s", [_L0 + _STRIDE], [_L1 + 5 * _STRIDE], [_BLEN])
    vs = v.get_violations()
    assert len(vs) >= 1, "违例未记账（异常抛出导致证据丢失）"
    assert vs[0]["kind"] == "CV2"


# ============================================================
# S5-2 / H2：CV1 搬移长度一致性
# ============================================================

def test_s5_2_cv1_positive_zero_violation(v, te):
    """正例：块数与长度都正确 ⟹ 零违例（防误报）。"""
    _register_2layers(te)
    v.reset_violations()
    te.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [_BLEN])
    assert v.get_violations() == []


def test_s5_2_cv1_short_copy_raises(v, te):
    """★短搬（偏小）→ 尾部残留旧数据 = 乱码，必须 raise。"""
    _register_2layers(te)
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV1"):
        te.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [1024])


def test_s5_2_cv1_over_copy_raises(v, te):
    """★★超搬（偏大）→ 踩坏相邻 block = 乱码，必须 raise。

    ★这是**同义反复**的回归门：若 `expected_size` 从 `length_list` 自身反推，
    则"实 9999 == 应 9999"永远自洽，本用例**必 FAIL**（实测已踩坑）。
    独立性来自 `register_memory(block_len=4096)` 的**声明值**。
    """
    _register_2layers(te)
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV1"):
        te.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [9999])


def test_s5_2_cv1_count_mismatch_raises(v, te):
    """源/目标块数不等 → 越界或漏搬，必须 raise。

    ★为什么经 `on_transfer` 走也断言 CV1：`contract.py:241` 中 CV1 是**第一个**
    被调用的校验器 ⟹ 块数不等时由 CV1 拦下（此顺序本身也是真契约的一部分）。
    """
    _register_2layers(te)
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV1"):
        te.batch_transfer_sync_read(
            "s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE, _L0 + 4 * _STRIDE], [_BLEN]
        )


def test_s5_2_cv1_expected_size_from_declaration_not_lengths(v):
    """★独立依据的真契约：`ctx["expected_size"]` 来自注册声明，
    **不得**等于传入的 `length_list`（否则是同义反复、测试无区分度）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    _register_2layers(eng)
    # 传一个**故意错**的长度，看推导出的 expected 是否仍是声明值 4096
    ctx = eng._ctx_for([_L0], [_L0], [9999], None, "read")
    assert ctx is not None
    assert ctx["expected_size"] == _BLEN, (
        f"expected_size 被 length_list 污染（{ctx['expected_size']}），"
        "属同义反复 ⟹ 超搬/短搬永远抓不到"
    )


# ============================================================
# S5-3 / H3：CV2 身份映射（★乱码根因）
# ============================================================

def test_s5_3_cv2_identity_mismatch_raises(v, te):
    """★★乱码根因：P 端**层0**块3 搬到 D 端**层1**块5 ⟹ 跨层串位，必须 raise。"""
    _register_2layers(te)
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV2"):
        te.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L1 + 5 * _STRIDE], [_BLEN])


def test_s5_3_cv2_same_layer_block_remap_is_legal(v, te):
    """★★**假阳性回归门**（2026-09-19 亲验修正）：同层块号不同是**合法**的。

    真源码 `mooncake_hybrid_connector.py:694-696`：
    ```
    src = src_layer_base_addr + local_block_id[0] * block_stride
    dst = dst_layer_base_addr + remote_block_id[0] * block_stride
    ```
    其中 `local_block_id`（P 端）与 `remote_block_id`（D 端）是**两个独立变量**，
    由 `group_concurrent_contiguous` 按索引配对 ⟹ **块号本来就允许不同**。

    ★原实现要求 `s_id == d_id` ⟹ 对"P 端块3 → D 端块9"这种**合法搬移误报乱码**
    （已实测复现）。本用例即该假阳性的回归门：必须**放行**，且留痕。
    """
    _register_2layers(te)
    v.reset_violations()
    te.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE], [_BLEN])
    assert v.get_violations() == [], (
        f"★同层块号重映射被误报为乱码（假阳性）：{v.get_violations()}"
    )
    remapped = v.get_remapped()
    assert remapped and remapped[0]["src"] == (0, 3) and remapped[0]["dst"] == (0, 9), (
        f"未留下重映射痕迹（诊断信息丢失）：{remapped}"
    )


def test_s5_3_cv2_layer_decode_is_unique(v):
    """★★层号反解必须**唯一**（实测踩坑的回归门）。

    原实现"第一个能整除的层即命中"会把 `_L1 + 5*stride` 解成 `(0, 65541)`
    （因 `_L1-_L0` 恰能整除 stride），**层号全错**。正解：取"最大 base <= addr"。

    ★★断言对象（亲验修正）：层号反解错误**不改变"报不报"**（因错位两侧都被
    同一规则误判时仍不等 ⟹ 照样 raise），只改变**报出的层号**。
    ⟹ 必须断言**报告内容里的层号**，不能只断言"是否 raise"
    （对旧实现退回后实测：只断言 raise 的用例**无法区分**，反证失败）。
    """
    from hardening import cv2_identity

    ctx = {
        "block_stride": _STRIDE,
        "src_layer_base_addrs": [_L0, _L1],
        "dst_layer_base_addrs": [_L0, _L1],
    }
    # 同层不同块：旧实现把 dst 解成层 0、块 65541 ⟹ 报出的 dst 块号会是天文数字；
    # 新实现解成层 0、块 9 ⟹ 且因**同层**而放行（块号不同合法）。
    v.reset_violations()
    assert cv2_identity([_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE], ctx) is True
    remapped = v.get_remapped()
    assert remapped and remapped[0]["dst"] == (0, 9), (
        f"★层号/块号反解错误：{remapped}（正确应为 dst=(0,9)）"
    )
    # 跨层：必须报出正确的层号 0 与 1（旧实现会报成 (0,3) vs (0,65539)）
    v.reset_violations()
    with pytest.raises(v.ValidationError) as ei:
        cv2_identity([_L0 + 3 * _STRIDE], [_L1 + 3 * _STRIDE], ctx)
    msg = str(ei.value)
    assert "源层 0" in msg and "目标层 1" in msg, (
        f"★报告里的层号不对（层号反解不唯一）：{msg}"
    )




def test_s5_3_cv2_count_mismatch_raises(v, te):
    """块数不一致 → raise。

    ★粒度说明（亲验）：经 `on_transfer` 走时，**CV1 先于 CV2 被调用**
    （`contract.py:241-242`），块数不等会先被 CV1 拦下 ⟹ 此处直接调
    `cv2_identity` 验证 **CV2 自身的**块数判据（否则测的是 CV1）。
    """
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV2"):
        v.cv2_identity([_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE, _L0 + 4 * _STRIDE], None)


def test_s5_3_cv2_tuple_form_same_semantics_as_address(v):
    """★元组形态必须与地址形态**同一语义**（层号一致即可，块号可不同）。

    真源码的 `local_block_id`/`remote_block_id` 就是**分组后的块号序列**
    （`mooncake_hybrid_connector.py:691`），二者按索引配对、**值可不同**。

    ★原实现在此处要求"身份全等" ⟹ 与地址形态判法**不一致**，属同一类假阳性。
    """
    # 同层、块号不同 ⟹ 合法（P 端块1 -> D 端块9），应放行 + 留痕
    v.reset_violations()
    assert v.cv2_identity([(0, 1)], [(0, 9)], None) is True
    assert v.get_violations() == [], f"同层重映射被误报：{v.get_violations()}"
    assert v.get_remapped(), "未留重映射痕迹"
    # 跨层 ⟹ 真乱码，必须 raise
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV2"):
        v.cv2_identity([(0, 1)], [(1, 1)], None)
    # 层集合缺失（少了某层）⟹ 结构错，必须 raise
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV2"):
        v.cv2_identity([(0, 1), (1, 2)], [(0, 1), (0, 2)], None)


def test_s5_3_real_anchor_exists():
    """★真契约门控：CV2 依赖的真源码锚点必须存在（防"凭想象写"）。"""
    if not _REAL_HAS_CONNECTOR or not _REAL_HAS_STRIDE:
        pytest.skip("本地无 vllm_ascend_src 归档 ⟹ 跳过真源码对照")
    assert _grep_real("src_layer_base_addr + local_block_id") > 0
    assert _grep_real("length = block_len \\* len") > 0


# ============================================================
# S5-4 / H4：CV3 时序（⚠️ P1 非 MVP，但边界必须正确）
# ============================================================

def test_s5_4_cv3_real_record_format_is_session_first(v, te):
    """★★真记录格式：`contract.py:239` 是 `(session_id, n_blocks, total)`，
    **第一列不是 kind**。原实现按 `(kind,...)` 判 ⟹ 正例被误报（真 bug）。

    本用例即该 bug 的回归门：正常传输必须**零违例**。
    """
    _register_2layers(te)
    v.reset_violations()
    te.batch_transfer_sync_read("sess-abc", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [_BLEN])
    assert v.get_violations() == [], (
        f"正常传输被误报（CV3 按错格式解读真记录）：{v.get_violations()}"
    )


def test_s5_4_cv3_empty_session_raises(v):
    """session_id 为空 → 真源码必传会话，raise。"""
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV3"):
        v.cv3_order([("", "1", "4096")], None)


def test_s5_4_cv3_bad_format_raises(v):
    """记录条数不足（真格式是 3 元组）→ raise。"""
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV3"):
        v.cv3_order([("sess",)], None)


def test_s5_4_cv3_bad_direction_raises(v):
    """方向非法（`ctx["kind"]`）→ raise。"""
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV3"):
        v.cv3_order([("sess", "1", "4096")], {"kind": "teleport"})


def test_s5_4_order_ok_normal_wait_is_legal(v):
    """★正常路径：真硬件上 `wait()` 未 record 的事件是**合法阻塞等待**，
    **不得**误报（原实现无条件 raise ⟹ 误报，本用例是回归门）。
    """
    import mock_torch_npu.npu_runtime as rt

    v.reset_violations()
    rt.FakeEvent().wait()
    assert v.get_violations() == [], f"合法等待被误报：{v.get_violations()}"


def test_s5_4_order_ok_record_then_wait_same_stream(v):
    """正例：record→wait 同流 ⟹ 零违例。"""
    import mock_torch_npu.npu_runtime as rt

    v.reset_violations()
    s = rt.FakeStream()
    ev = rt.FakeEvent()
    ev.record(s)
    ev.wait(s)
    assert v.get_violations() == []


def test_s5_4_order_ok_cross_stream_raises(v):
    """★跨流 wait（record 于 s1、wait 于 s2）⟹ raise。

    ★该判据依赖 `FakeEvent.record` **记下 stream**；原实现忽略 `stream` 参数
    ⟹ 判据永远不生效（本用例是回归门）。
    """
    import mock_torch_npu.npu_runtime as rt

    v.reset_violations()
    s1, s2 = rt.FakeStream(), rt.FakeStream()
    ev = rt.FakeEvent()
    ev.record(s1)
    with pytest.raises(v.ValidationError, match="CV3"):
        ev.wait(s2)


def test_s5_4_order_ok_injection_channels(v):
    """★注入（CP54，阶段 8）两条等价通道都必须能触发 raise：
    ① 事件自打 `_injected_early`；② 全局 `enable_injection("event_early")`。
    """
    import mock_torch_npu.npu_runtime as rt

    v.disable_injection()
    # 通道 ①
    v.reset_violations()
    ev = rt.FakeEvent()
    ev._injected_early = True
    with pytest.raises(v.ValidationError, match="CV3"):
        ev.wait()
    # 通道 ②
    v.reset_violations()
    v.enable_injection("event_early")
    try:
        assert v.injection_enabled("event_early")
        with pytest.raises(v.ValidationError, match="CV3"):
            rt.FakeEvent().wait()
    finally:
        v.disable_injection()
    assert not v.injection_enabled("event_early")


# ============================================================
# S5-5 / H5：CV4 HCCL 组账本配平
# ============================================================

def test_s5_5_cv4_balanced_after_sleep(v):
    """★配平正例：建组 → sleep（销毁）→ 断言 sleep 后活跃为 0。"""
    from mock_hcom.ledger import HcclGroupLedger

    led = HcclGroupLedger()
    led.create("g0", ["0", "1"])
    led.create("g1", ["0", "1"])
    assert v.cv4_ledger(led) is True
    led.sleep_all()
    v.reset_violations()
    assert v.cv4_ledger(led, {"after_sleep": True}) is True
    assert v.get_violations() == []


def test_s5_5_cv4_leak_after_sleep_raises(v):
    """★泄漏：sleep 后仍有活跃组 ⟹ raise（句柄泄漏 → wakeup 复用冲突）。

    ★真契约依据 `sleep_mem_optimized.py:52/60-64`：`hccl.sleep()` 销毁**全部**组。
    """
    from mock_hcom.ledger import HcclGroupLedger

    led = HcclGroupLedger()
    led.create("g0", ["0"])
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV4"):
        v.cv4_ledger(led, {"after_sleep": True})


def test_s5_5_cv4_ledger_self_consistency(v):
    """★记账自洽：`create - destroy` 必须等于 `balance`（防记了没销毁 / 销毁没记）。"""
    from mock_hcom.ledger import HcclGroupLedger

    led = HcclGroupLedger()
    led.create("g0", ["0"])
    led.create("g1", ["0"])
    led.destroy("g0")
    v.reset_violations()
    assert v.cv4_ledger(led) is True
    assert v.get_violations() == []


def test_s5_5_cv4_destroy_exceeds_create_raises(v):
    """★销毁次数超创建 ⟹ 负活跃数，raise（记账错/重复销毁）。"""
    from mock_hcom.ledger import HcclGroupLedger

    led = HcclGroupLedger()
    led.destroy("never-created")  # 真 HcclGroupLedger 也会 counts["destroy"] += 1
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV4"):
        v.cv4_ledger(led)


def test_s5_5_cv4_default_ledger_singleton(v):
    """缺省 ledger=None ⟹ 取进程单例（真挂点：`mock_hcom.ledger.get_ledger`）。"""
    from mock_hcom.ledger import get_ledger, reset_ledger

    reset_ledger()
    led = get_ledger()
    led.create("singleton-g", ["0"])
    led.sleep_all()
    v.reset_violations()
    assert v.cv4_ledger() is True
    assert v.get_violations() == []


# ============================================================
# S5-6 / 反证：校验器**真在拦**（不是别处 raise）
# ============================================================

@pytest.mark.parametrize(
    "writer",
    [
        lambda te: te.batch_transfer_sync_read(
            "s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [1024]  # 短搬
        ),
        lambda te: te.batch_transfer_sync_read(
            "s", [_L0 + 3 * _STRIDE], [_L1 + 5 * _STRIDE], [_BLEN]  # 身份错位
        ),
    ],
)
def test_s5_6_counterfactual_disable_validators(v, te, writer):
    """★★反证：关掉校验器后，**同一违例必须不再 raise**。

    若关掉后仍 raise，说明 raise 来自别处 ⟹ 前面的"抓到违例"用例
    **不能证明校验器有效**（自证陷阱）。
    """
    _register_2layers(te)
    v.reset_violations()
    v.set_enabled(False)
    try:
        writer(te)
        assert v.get_violations() == [], "校验器已关却仍有记账 ⟹ 违例来自别处"
    finally:
        v.set_enabled(True)


def test_s5_6_enabled_flag_roundtrip(v):
    """开关语义：默认 True，关后 False，复位。"""
    try:
        v.set_enabled(False)
        assert v.is_enabled() is False
    finally:
        v.set_enabled(True)
    assert v.is_enabled() is True


# ============================================================
# S5-7：★阶段出口 —— 正常路径（SC1-SC5/SC7/SC8 形态）零违例
# ============================================================

def test_s5_7_export_gate_normal_paths_zero_violation(v, te):
    """★阶段出口判据：**门② 生效** = 正常路径零违例。

    覆盖三条真调用形态（对齐真源码的三种传输入口）：
    1. `batch_transfer_sync_read`（D 端拉，`mooncake_hybrid_connector.py:705`）
    2. `batch_transfer_sync_write`（P 端推，`mooncake_layerwise_connector.py:497`）
    3. `transfer_sync`（单块，doc 26 §6.2 mock 面必覆盖）

    以及**多块**批量（真源码 `grouped_local_block_ids` 是多块分组）。
    """
    _register_2layers(te)
    v.reset_violations()

    # 1) D 端拉：层0 三块
    te.batch_transfer_sync_read(
        "sess-read",
        [_L0 + 1 * _STRIDE, _L0 + 2 * _STRIDE, _L0 + 3 * _STRIDE],
        [_L0 + 1 * _STRIDE, _L0 + 2 * _STRIDE, _L0 + 3 * _STRIDE],
        [_BLEN, _BLEN, _BLEN],
    )
    # 2) P 端推：层1 两块
    te.batch_transfer_sync_write(
        "sess-write",
        [_L1 + 4 * _STRIDE, _L1 + 5 * _STRIDE],
        [_L1 + 4 * _STRIDE, _L1 + 5 * _STRIDE],
        [_BLEN, _BLEN],
    )
    # 3) 单块
    te.transfer_sync("sess-single", _L0 + 7 * _STRIDE, _L0 + 7 * _STRIDE, _BLEN)

    assert v.get_violations() == [], (
        f"★阶段出口未过：正常路径出现违例 {v.get_violations()}"
    )


def test_s5_7_per_layer_stride_heterogeneous(v):
    """★★**逐层异构 stride** 回归门（2026-09-19 加固，验证代理发现）。

    真源码 `mooncake_hybrid_connector.py:693` 的 `block_stride_per_addr` 是
    **逐层列表**（DSV4 的 `compress_ratios` 含 0/128/4 ⟹ 不同层 KV 结构不同）。
    ★原 `_ctx_for` 用"**全局去重取唯一 stride**"（`len(strides)==1` 否则返回
    `None`）⟹ 多层异构时 ctx 为 None ⟹ **跨层乱码静默漏报**（已实测复现）。
    修正：ctx 给 `block_stride_per_layer` 逐层表，校验器按层号取值。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    eng.register_memory(_L0, 0x1000 * 2048, stride=0x1000, block_len=_BLEN)
    eng.register_memory(_L1, 0x2000 * 2048, stride=0x2000, block_len=_BLEN)  # ★不同 stride
    v.reset_violations()
    # 跨层错位必须被抓（原实现在此**静默通过**）
    with pytest.raises(v.ValidationError, match="CV2"):
        eng.batch_transfer_sync_read("s", [_L0 + 3 * 0x1000], [_L1 + 3 * 0x2000], [_BLEN])


def test_s5_7_per_layer_block_len_heterogeneous(v):
    """★★**逐层异构 block_len** 回归门（2026-09-19 加固，验证代理发现）。

    真源码 `:695` 的 `block_len_per_addr` 也是**逐层列表**。
    ★原 `_ctx_for` 用"全局去重取唯一 block_len" ⟹ 多层异构时 `expected_size`
    缺失 ⟹ **超搬/短搬静默通过**（CV1 核心判据失效，已实测复现）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    eng.register_memory(_L0, 0x1000 * 2048, stride=_STRIDE, block_len=4096)
    eng.register_memory(_L1, 0x1000 * 2048, stride=_STRIDE, block_len=8192)  # ★不同 block_len
    # 层0 超搬 → 必须被抓（原实现静默通过）
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV1"):
        eng.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 3 * _STRIDE], [9999])
    # 层1 用**正确**长度 8192 → 放行
    v.reset_violations()
    eng.batch_transfer_sync_read("s", [_L1 + 3 * _STRIDE], [_L1 + 3 * _STRIDE], [8192])
    assert v.get_violations() == [], f"层1 正确长度被误报：{v.get_violations()}"
    # 层1 用**层0 的长度** 4096 → 必须被抓（证明取的是"该层"的值，非全局值）
    v.reset_violations()
    with pytest.raises(v.ValidationError, match="CV1"):
        eng.batch_transfer_sync_read("s", [_L1 + 3 * _STRIDE], [_L1 + 3 * _STRIDE], [4096])


def test_s5_7_unresolvable_address_skips_not_raises(v):
    """★反解失败（层未声明 stride）⟹ **跳过**而非 raise（防误报）。

    ”宁可漏报不误报“：反解失败的常见原因是**信息不足**，不是地址非法。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    eng.register_memory(_L0, 0x1000 * 8)  # ★未声明 stride
    v.reset_violations()
    # 有层基址但无法反解 ⟹ 不得 raise
    eng.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE], [4096])
    assert v.get_violations() == [], f"信息不足时误报：{v.get_violations()}"


def test_s5_7_no_ctx_falls_back_not_crashes(v):
    """★降级不崩：未声明 stride/block_len 时 ⟹ 退回弱判据，**不误报不崩**。

    ★语义边界（诚实标注）：此情形下 CV2 的地址反解**不可用**，
    只做块数判据 ⟹ **强身份校验未生效**。这是"宁可漏报不误报"的取舍，
    不得当成"已验身份"。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    eng = MockTransferEngine()
    eng.initialize("h", "tcp", "cpu")
    eng.register_memory(_L0, _STRIDE * 8)  # ★未声明 stride/block_len
    v.reset_violations()
    # 带违例特征的调用（不同块号），但无 ctx ⟹ 应放行（弱判据）
    eng.batch_transfer_sync_read("s", [_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE], [4096])
    assert v.get_violations() == [], "无 ctx 时应降级放行（不误报）"
    # ★同时验证"确实降级了"（而非意外通过强判据）
    ctx = eng._ctx_for([_L0 + 3 * _STRIDE], [_L0 + 9 * _STRIDE], [4096], None, "read")
    assert ctx is None or "block_stride" not in ctx, (
        "未声明 stride 却推导出了 block_stride ⟹ 推断逻辑超出契约"
    )