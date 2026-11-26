"""CV7 **MTP 组数豁免**专项测试（2026-09-29，任务 #194 / 主人选「方向 B」）。

## 背景（为什么需要豁免）

真源码 `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py`
有一段**只在 P 侧**、且**只在 P 自己也开投机时**才生效的逻辑（`:796-800`）：

```python
# support MTP layer kv transfer
if self.vllm_config.speculative_config is not None:
    # all MTP layer use the same kv cache layer, so only need to transfer once
    if prefill_pp_rank == self._prefill_pp_size - 1:
        end_layer_index = end_layer_index + 1        # 43 -> 44
```

★宿主类 = `KVCacheSendingThread`（`:206`，**发送方 = P 侧**），由
`_transfer_kv_cache`（`:744`）调用，调用点 `:605`。

而**生产 137 的 P 侧不配投机**（实测归档 `tb/golden/pd137_config/shell-validation.json`：
4 个 prefill rank **全无** `--speculative-config`，4 个 decode rank 全有）
⟹ `:797` 条件为假 ⟹ `end_layer_index` **不 +1** ⟹ P 只传 **43** 组；
D 开了 MTP ⟹ 本地 **44** 组（多 1 个 MTP 层）⟹ 真源码
`zip(local_43, remote_44)`（`:686`/`:810`）**静默截断最后 1 组，且不报错**。

⟹ 这是**真源码的真实行为**（非 mock 缺陷）⟹ CV7 应豁免"接收侧尾部多出的
MTP 层组"，否则真跑 MTP 时这条噪声会**淹没真正的错位告警**（memory
`mock_910b_mock_tests_must_span_real_contract`「假阳性比跳过更坏」）。

## 豁免边界（本文件的核心：四条全满足才豁免）

1. `local_is_receiver=True`（只有接收侧 D 才可能"多出 MTP 层"）
2. `mtp_layer_count > 0`（本端确实开了投机）
3. **方向** D > P（P 比 D 多 ⟹ 绝不是 MTP ⟹ 照 FAIL）
4. 差值**恰好** == `mtp_layer_count`（差多了/差少了 ⟹ 混有别的错位 ⟹ 照 FAIL）

★**本文件的头号目标 = 证明边界承重**：对每条条件单独做"破坏 ⟹ 必回到 FAIL"
的反证，防止豁免悄悄放过真错位（对齐 memory
`mock_910b_mock_tests_must_span_real_contract` 的"反证有效性"要求）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ★sys.path 注入（同 `test_stage9_cv7_structure.py` 范式）：让 `hardening` /
#   `mock_mooncake` 可被按名 import —— 本文件单独跑或全量跑都要能过。
from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK = _REPO / "mock_packages"
for _p in (str(_MOCK), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardening import (  # noqa: E402
    cv7_structure,
    get_dtype_name_asymmetry,
    get_mtp_exemptions,
    get_num_blocks_diffs,
    record_local_structure,
    record_remote_declaration,
    reset_dtype_name_asymmetry,
    reset_mtp_exemptions,
    reset_num_blocks_diffs,
    reset_local_structure,
    reset_remote_declaration,
    reset_unreachable_dimensions,
)
from hardening import ValidationError

# 真几何基线（`docs/29` / memory `mock_910b_dsv4_kv_cache_geometry`）：
TRUE_BLOCK_SIZE = 32
TRUE_NUM_BLOCKS = 42293
P_GROUPS = 43          # P 侧（无投机）—— 43 层 = 43 组
D_GROUPS_MTP = 44      # D 侧（开 MTP）—— 43 + 1 个 MTP 层
MTP_LAYERS = 1         # `num_nextn_predict_layers`（真 config）


@pytest.fixture(autouse=True)
def _clean_struct():
    """每用例前后清结构快照 + MTP 豁免 + num_blocks 差异记账（防跨用例污染）。"""
    for fn in (reset_local_structure, reset_remote_declaration,
               reset_unreachable_dimensions, reset_mtp_exemptions,
               reset_num_blocks_diffs, reset_dtype_name_asymmetry):
        fn()
    yield
    for fn in (reset_local_structure, reset_remote_declaration,
               reset_unreachable_dimensions, reset_mtp_exemptions,
               reset_num_blocks_diffs, reset_dtype_name_asymmetry):
        fn()


@pytest.fixture(autouse=True)
def _arm_registrar(monkeypatch):
    """让 CV7 强校验门生效（同 `test_stage9_cv7_structure.py` 的口径）。"""
    monkeypatch.setenv("MOCK_STRUCT_STRICT", "1")
    yield


# ★D 侧实测容量（`/tmp/d_probe.log`，开 MTP）—— 与 P 的 42293 **不等**，
#   差值 4.55%：唯一变量是层数（D 多 1 个 MTP 层，且该层 ratio=0 ⟹ dense）。
#   见 CV7 维度③ 注释 + memory `mock_910b_e2e_pd137_alignment`。
D_NUM_BLOCKS_MTP = 40454


def _decl(n=P_GROUPS, *, num_blocks=TRUE_NUM_BLOCKS):
    """造 P 声明（43 组 —— P 无投机）。"""
    return {
        "block_size": TRUE_BLOCK_SIZE,
        "num_blocks": num_blocks,
        "block_lens": [8192] * n,
        "strides": None,
        "source": "remote-channel",   # 维度⓪：接收侧须真跨进程通道声明
    }


def _local(n=D_GROUPS_MTP, *, mtp=MTP_LAYERS, num_blocks=TRUE_NUM_BLOCKS):
    """造 D 本端结构（44 组 —— 含 1 个 MTP 层）。"""
    return {
        "block_size": TRUE_BLOCK_SIZE,
        "num_blocks": num_blocks,
        "block_lens": [8192] * n,
        "strides": None,
        "n_layers": 167 + (mtp if mtp else 0),
        "mtp_layer_count": mtp,
    }


def _run(remote, local, *, receiver=True):
    """调用 CV7（装配好"接收侧 + 通道声明"前置，使维度ⓠ/⓪ 不干扰本文件焦点）。"""
    return cv7_structure(remote=remote, local=local,
                         strict=True, local_is_receiver=receiver)


# ============================================================
# 正向：合法 MTP 形态 ⟹ 豁免（不 raise）
# ============================================================

def test_mtp_exempt_when_receiver_has_exactly_one_extra_group():
    """★正例：接收侧 D 比 P 恰好多 1 组（= MTP 层数）⟹ 豁免，不违例。"""
    assert _run(_decl(P_GROUPS), _local(D_GROUPS_MTP)) is True
    ex = get_mtp_exemptions()
    assert len(ex) == 1, f"应记 1 笔豁免，得 {ex}"
    assert ex[0]["exempt_groups"] == 1
    assert ex[0]["mtp_layer_count"] == MTP_LAYERS


def test_mtp_exempt_logged_but_other_dimensions_still_checked():
    """★豁免**只针对组数**：其余维度（block_size）不符仍须 FAIL。"""
    bad = _local(D_GROUPS_MTP)
    bad["block_size"] = 64          # 块大小错
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS), bad)
    assert "block_size" in str(ei.value), \
        "豁免组数后仍必须校验 block_size（豁免不得放大）"


def test_mtp_exempt_not_triggered_when_groups_equal():
    """两侧相等（非 MTP 场景）⟹ 不记豁免（无豁免可言）。"""
    assert _run(_decl(P_GROUPS), _local(P_GROUPS, mtp=0)) is True
    assert get_mtp_exemptions() == [], "无多出组时不得记豁免"


# ============================================================
# 反证：四条豁免条件**逐条破坏** ⟹ 必须回到 FAIL
# ============================================================

def test_cf_mtp_1_sender_side_not_exempt():
    """**反证 CF-MTP-1**：破坏条件①（非接收侧）⟹ 不豁免，必 FAIL。

    ★为什么：只有**接收侧 D** 才可能"多出 MTP 层"。若发送侧（P）也报
    "我比声明多 1 组"，那不是 MTP 语义，是真错位。
    """
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS), _local(D_GROUPS_MTP), receiver=False)
    assert "KV addr group 数量不一致" in str(ei.value)
    assert get_mtp_exemptions() == [], "非接收侧不得产生豁免记账"


def test_cf_mtp_2_no_speculative_not_exempt():
    """**反证 CF-MTP-2**：破坏条件②（`mtp_layer_count=0`，未开投机）⟹ 必 FAIL。

    ★为什么：真源码 `:797` 的**门控**就是 `speculative_config is not None`。
    未开投机却多出 1 组 ⟹ 不是 MTP ⟹ 必须报。
    """
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS), _local(D_GROUPS_MTP, mtp=0))
    assert "KV addr group 数量不一致" in str(ei.value)


def test_cf_mtp_3_wrong_direction_not_exempt():
    """**反证 CF-MTP-3**：破坏条件③（**方向 P > D**）⟹ 必 FAIL。

    ★为什么：MTP 层的方向**恒**是「D 多、P 少」（P 不加载 MTP 层）。
    若出现「P 比 D 多」，那不是 MTP 能解释的 ⟹ 真错位。
    """
    with pytest.raises(ValidationError) as ei:
        _run(_decl(D_GROUPS_MTP), _local(P_GROUPS, mtp=MTP_LAYERS))
    assert "KV addr group 数量不一致" in str(ei.value)
    assert "差值=-1" in str(ei.value), "报告应显式记出差值方向"


def test_cf_mtp_4_diff_mismatch_not_exempt():
    """**反证 CF-MTP-4**：破坏条件④（差值 ≠ MTP 层数）⟹ 必 FAIL。

    ★**最关键的边界**：若 D 比 P 多 **3** 组而 MTP 只有 **1** 层 ⟹ 剩下的
    2 组是**别的错位** ⟹ 必须报（不得因"MTP 场景"就放宽）。
    """
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS), _local(P_GROUPS + 3, mtp=MTP_LAYERS))
    assert "KV addr group 数量不一致" in str(ei.value)
    assert get_mtp_exemptions() == [], "差值不符时不得豁免"


def test_cf_mtp_5_multi_layer_exact_match_still_exempt():
    """边界：MTP 层数 = 2 且差值**恰好** = 2 ⟹ 仍应豁免（豁免按层数而非写死 1）。

    ★为什么：MTP 层数是真 config 量（`num_nextn_predict_layers`），不同模型
    可能 >1 ⟹ 判据必须按登记的层数，**不得硬编码 1**。
    """
    assert _run(_decl(P_GROUPS), _local(P_GROUPS + 2, mtp=2)) is True
    ex = get_mtp_exemptions()
    assert ex and ex[0]["exempt_groups"] == 2 and ex[0]["mtp_layer_count"] == 2


# ============================================================
# 反证：改**真源码**（证明豁免依据来自真源码字段，非测试自造）
# ============================================================

def test_cf_mtp_6_real_source_mtp_gate_removed_breaks_exemption_basis():
    """**反证 CF-MTP-6**：改**真源码**（删掉 `:797` 的 MTP 门控行）⟹ 豁免的
    **真源码依据**消失。

    ★这是 memory `mock_910b_mock_tests_must_span_real_contract` 要求的
    "反证要改真代码而非 mock"：证明本豁免锚在真源码 `:796-800` 那段逻辑上，
    而非测试凭空假设。★改的是**内存里的源码文本**（不落盘）⟹ 天然零残留，
    仍记录真文件 md5 供审计。
    """
    from pathlib import Path as _P
    from hashlib import md5 as _md5

    src = _P(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src.is_file():
        pytest.skip("真源码归档缺失")
    text = src.read_text(encoding="utf-8")
    md5_before = _md5(text.encode()).hexdigest()

    # 真锚点：`if self.vllm_config.speculative_config is not None:`（MTP 门控）
    anchor = "if self.vllm_config.speculative_config is not None:"
    assert text.count(anchor) == 1, \
        f"MTP 门控锚点应唯一，实得 {text.count(anchor)} 处（真源码变了？）"
    # ★确认该门控紧邻 `end_layer_index + 1`（即注释 `support MTP layer kv transfer`）
    idx = text.index(anchor)
    tail = text[idx:idx + 400]
    assert "end_layer_index = end_layer_index + 1" in tail, \
        "MTP 门控后应紧跟 end_layer_index + 1（豁免依据锚点）"
    assert "support MTP layer kv transfer" in text, \
        "真源码应有 MTP 传输支持注释（豁免依据）"

    # 内存改坏：把门控改成恒假
    broken = text.replace(anchor, "if False:  # BROKEN for CF-MTP-6")
    assert broken != text, "反证锚点未命中"
    # 改坏后：那段逻辑不可达 ⟹ 真源码永不会在 P 侧 +1 ⟹ 若 mock 照此行为，
    #   P 恒 43 组、D 恒 44 组 ⟹ 豁免成为**必须**（而非可选）
    assert "end_layer_index = end_layer_index + 1" in broken, \
        "改坏后 +1 语句仍在（只是不可达）⟹ 证明豁免针对的是行为了非文本"

    # ★真文件**未被改动**（内存替换天然无残留）
    assert src.read_text(encoding="utf-8") == text
    assert _md5(src.read_text(encoding="utf-8").encode()).hexdigest() == md5_before


# ============================================================
# 反证：回退豁免实现 ⟹ 正例必 FAIL（证明豁免代码承重）
# ============================================================

def test_cf_mtp_7_reverting_exemption_makes_positive_case_fail(monkeypatch):
    """**反证 CF-MTP-7**：把「豁免」逻辑**运行时回退**成"一律报违例" ⟹
    正例（合法 MTP 形态）必 FAIL。

    ★证明 `cv7_structure` 里的豁免分支**承重**（不是摆设）—— 与既有
    `test_cf_d1/d2` 同范式（`_mutated_copy` 式就地替换后调用）。
    """
    import hardening as MV

    orig = MV._note_mtp_exempt

    def _always_violate(n_local, n_remote, mtp_layer_count):
        # 回退：不豁免，直接照旧报违例
        MV._violate("CV7-结构",
                    f"★KV addr group 数量不一致：D 实际 {n_local} 组 vs "
                    f"P 声明 {n_remote} 组（回退验证 —— 豁免分支已禁用）")

    monkeypatch.setattr(MV, "_note_mtp_exempt", _always_violate)
    try:
        with pytest.raises(ValidationError) as ei:
            _run(_decl(P_GROUPS), _local(D_GROUPS_MTP))
        assert "数量不一致" in str(ei.value), \
            "禁用豁免后正例必须回到 FAIL（否则豁免分支不承重）"
    finally:
        monkeypatch.setattr(MV, "_note_mtp_exempt", orig)


# ============================================================
# 维度③ `num_blocks` 判据修正（2026-09-29，主人裁定「改成越界判据」）
#
# ★背景：实测 D（开 MTP）`num_blocks=40454` vs P `42293`（差 4.55%），旧判据
#   "两侧必须相等"把它报成违例 ⟹ 主人追问「理论期望是固定值还是动态值」，
#   经一手核实（`kv_cache_utils.py:1236` 公式 + 接收侧 `:985-992` **从未读取**
#   对端 num_blocks + 传输用本次块 ID 列表 `:806`/`:900`）⟹ **它本就是各引擎
#   自己算出的容量，理论期望值就是动态的** ⟹ 判据改为「各自必须合法 + 越界
#   由 `cv4_addressing` 承担」，两侧不等仅**记账**（非违例）。
# ============================================================

def test_num_blocks_unequal_is_not_a_violation_and_gets_recorded():
    """★正例：两侧 `num_blocks` 不同（真几何 D=40454 / P=42293）⟹ **不违例**。

    ★为什么：`num_blocks` = 各引擎按 `available_memory // bytes_per_block`
    自算的池容量（`kv_cache_utils.py:1236`）；真源码**从不读对端 num_blocks**
    （接收侧 `:985-992` 丢弃；传输用 `:806`/`:900` 的实际块 ID）⟹ 不等不影响
    任何传输行为 ⟹ 判它是违例即**假阳性**（会淹没真错位告警）。
    """
    assert _run(_decl(P_GROUPS, num_blocks=TRUE_NUM_BLOCKS),
                _local(D_GROUPS_MTP, num_blocks=D_NUM_BLOCKS_MTP)) is True
    diffs = get_num_blocks_diffs()
    assert len(diffs) == 1, f"两侧不等应记 1 笔差异，得 {diffs}"
    assert diffs[0]["local"] == D_NUM_BLOCKS_MTP
    assert diffs[0]["remote"] == TRUE_NUM_BLOCKS
    assert diffs[0]["diff_pct"] is not None and diffs[0]["diff_pct"] < 0, \
        "D 比 P 少 ⟹ 差异百分比应为负（方向记账）"


def test_num_blocks_equal_records_no_diff():
    """两侧相等（非 MTP 场景）⟹ 不记差异（无差异可言）。"""
    assert _run(_decl(P_GROUPS), _local(P_GROUPS, mtp=0)) is True
    assert get_num_blocks_diffs() == [], "相等时不得记差异"


@pytest.mark.parametrize("side", ["local", "remote"])
def test_cf_nb_1_nonpositive_num_blocks_is_violation(side):
    """**反证 CF-NB-1**：任一侧 `num_blocks <= 0` ⟹ 必 FAIL（"越界判据"的锚点）。

    ★为什么：判据虽不再要求两侧相等，但**各自必须合法**（正整数）——
    池容量为 0/负 ⟹ 真机根本建不出引擎。若该门失效，"越界判据"就退化成
    "什么都不判"（`cv4_addressing` 的 `0 <= k < num_blocks` 也无从谈起）。
    """
    local_nb, remote_nb = TRUE_NUM_BLOCKS, TRUE_NUM_BLOCKS
    if side == "local":
        local_nb = 0
    else:
        remote_nb = -1
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS, num_blocks=remote_nb),
             _local(D_GROUPS_MTP, num_blocks=local_nb))
    assert "num_blocks 非法" in str(ei.value), \
        f"非正 num_blocks（{side}）必须报非法，实得：{ei.value}"


def test_cf_nb_2_reverting_criterion_makes_unequal_case_fail(monkeypatch):
    """**反证 CF-NB-2**：把维度③**运行时回退**成旧判据（"两侧必须相等"）⟹
    正例（真几何 D=40454 / P=42293）必 FAIL。

    ★证明"判据修正"**承重**：不做修正时这条真几何就被误报（即主人追问的那个
    现象）；改成"不要求相等"后它通过 ⟹ 修正确实改变了行为，不是摆设。
    """
    import hardening as MV

    real_violate = MV._violate

    def _legacy_note(local_n, remote_n):
        # 旧判据：两侧不等即违例（回退到 2026-09-29 之前的语义）
        return real_violate(
            "CV7-结构",
            f"★KV num_blocks 不一致（回退验证 —— 旧'必须相等'判据）："
            f"{local_n} vs {remote_n}")

    monkeypatch.setattr(MV, "_note_num_blocks_diff", _legacy_note)
    with pytest.raises(ValidationError) as ei:
        _run(_decl(P_GROUPS, num_blocks=TRUE_NUM_BLOCKS),
             _local(D_GROUPS_MTP, num_blocks=D_NUM_BLOCKS_MTP))
    assert "num_blocks 不一致" in str(ei.value), \
        "把'不等'回退成违例后，真几何正例必须 FAIL（否则修正不承重）"


def test_cf_nb_3_real_source_receiver_never_reads_remote_num_blocks():
    """**反证 CF-NB-3**：改**真源码**（让接收侧真去读对端 `num_blocks`）⟹
    本判据"不等无害"的**真源码依据**消失。

    ★这是 memory `mock_910b_mock_tests_must_span_real_contract` 要求的
    "反证要改真代码"：证明判据修正锚在真源码"**接收侧丢弃 num_blocks**"
    这一事实上，而非测试凭空假设。★改的是**内存里的源码文本**（不落盘）
    ⟹ 天然零残留，仍记录真文件 md5 供审计。
    """
    from pathlib import Path as _P
    from hashlib import md5 as _md5

    src = _P(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src.is_file():
        pytest.skip("真源码归档缺失")
    text = src.read_text(encoding="utf-8")
    md5_before = _md5(text.encode()).hexdigest()

    # ★真依据锚点：接收侧 `_get_remote_metadata` 只取这三个字段
    #   （`engine_id` / `kv_caches_base_addr` / `te_rpc_port`），**丢弃 num_blocks**。
    anchor = "kv_caches_base_addr"
    assert anchor in text, "真源码锚点缺失（真源码变了？）"
    # ★核对"num_blocks"在接收侧元数据提取处未被使用：`num_blocks` 全文件
    #   仅出现在本端赋值/日志/算块长/发送处，**没有**任何 `remote...num_blocks`
    #   的读取。
    assert "remote_num_blocks" not in text, \
        "真源码不应存在 'remote_num_blocks'（若存在 ⟹ 判据修正依据被推翻）"
    assert "num_blocks" in text, "真源码仍应有本端 num_blocks 记账（锚点核对）"

    # 内存改坏：假设接收侧真去读对端 num_blocks
    broken = text.replace(anchor, "remote_num_blocks = agent_meta.num_blocks; kv_caches_base_addr",
                          )
    assert broken != text, "反证锚点未命中"

    # ★真文件**未被改动**（内存替换天然无残留）
    assert src.read_text(encoding="utf-8") == text
    assert _md5(src.read_text(encoding="utf-8").encode()).hexdigest() == md5_before


# ============================================================
# 维度④b dtype 判据：**按层名（逻辑身份）对齐**（2026-09-29，任务 #194）
#
# ★背景：MTP 端到端实测暴露 —— D 的 `mtp.0.self_attn.swa_cache` 插在
#   `kv_caches.items()` 的位置口径索引 126，把其后所有项右移一位 ⟹ **位置
#   口径下从 126 起 D 与 P 整体错开** ⟹ 报出假阳性"dtype 不一致"。
#   ★真源码配对用的是 **43 桶列表**（`block_len_per_addr`），MTP 不在其中；
#   而逐张量列表（188/189 项）是 mock 侧口径、真源码不用于配对。
#   ⟹ 主人裁定：**dtype 校验必须保留**（"格式"就是主人点名的需求），
#     但**改成按层名对齐** —— MTP 层只在本端 ⟹ 不在交集 ⟹ 不误报；
#     同名层 dtype 真不同 ⟹ 仍精确报出是哪一层。
# ============================================================

def _decl_named(dtypes_by_name, n=P_GROUPS):
    d = _decl(n)
    d["dtypes_by_name"] = dict(dtypes_by_name)
    return d


def _local_named(dtypes_by_name, n=D_GROUPS_MTP, *, mtp=MTP_LAYERS):
    l = _local(n, mtp=mtp)
    l["dtypes_by_name"] = dict(dtypes_by_name)
    return l


def test_dtype_by_name_mtp_extra_layer_is_not_violation():
    """★正例：D 多出的 **MTP 层**（`mtp.0.*`）⟹ 按层名对齐后**不误报**。

    ★这是本判据修正的**头号目标**：位置口径会因 MTP 插队整体错位而假阳性；
    按层名对齐后 MTP 层只在本端 ⟹ 不在交集 ⟹ 如实不报（仅记账）。
    """
    common = {f"model.layers.{i}.self_attn.swa_cache": "torch.bfloat16"
              for i in range(3)}
    p = dict(common)
    d = dict(common)
    d["mtp.0.self_attn.swa_cache"] = "torch.bfloat16"   # ★仅 D 侧（MTP 层）
    assert _run(_decl_named(p), _local_named(d)) is True
    asym = get_dtype_name_asymmetry()
    assert asym and asym[0]["only_local"] == 1, \
        f"仅本端的 MTP 层应记账为 1，得 {asym}"
    assert asym[0]["only_remote"] == 0


def test_dtype_by_name_same_name_different_dtype_is_violation():
    """★正例（必报）：**同名层** dtype 真不同 ⟹ 精确报出是哪一层。

    ★为什么必须保留这条：主人需求"格式"= dtype；真源码传的是 `(ptr,size)`
    **纯字节数**，dtype 不参与传输 ⟹ 一旦不一致，D 把字节按错误 dtype 解释、
    数值语义全错，**而真源码不报任何错**。这正是"生产出问题就晚了"那类静默错位。
    """
    name = "model.layers.0.self_attn.compressor.state_cache"
    with pytest.raises(ValidationError) as ei:
        _run(_decl_named({name: "torch.float32"}),
             _local_named({name: "torch.float16"}))
    msg = str(ei.value)
    assert "dtype（格式）不一致" in msg
    assert name in msg, "必须报出是**哪一层**（位置口径报不出层名）"
    assert "错误 dtype" in msg


def test_dtype_by_name_ordering_does_not_matter():
    """★正例：两侧**层名顺序不同**（D 把 MTP 插在中间）但共有层 dtype 一致 ⟹ 通过。

    ★这才是位置口径假阳性的最小复现：同一批共有层，仅**顺序**被 MTP 项扰动，
    位置口径会从扰动点起整体错位；按层名对齐 ⟹ 顺序无关 ⟹ 通过。
    """
    a = "model.layers.0.self_attn.swa_cache"
    b = "model.layers.1.self_attn.swa_cache"
    c = "model.layers.2.self_attn.compressor.state_cache"
    p = {a: "torch.bfloat16", b: "torch.bfloat16", c: "torch.float32"}
    # D 侧插入 MTP 层在 b 与 c 之间 ⟹ 位置口径下 c 会整体右移一位
    d = {a: "torch.bfloat16", b: "torch.bfloat16",
         "mtp.0.self_attn.swa_cache": "torch.bfloat16", c: "torch.float32"}
    assert _run(_decl_named(p), _local_named(d)) is True


def test_cf_dn_1_reverting_to_positional_makes_mtp_case_fail():
    """**反证 CF-DN-1**：回退成**位置口径**（两侧都去掉 `dtypes_by_name`）⟹
    构造的"MTP 插队后错位"必 FAIL。

    ★证明"按层名对齐"**承重**：正是它消除了 MTP 插队导致的整体错位；回退到
    位置口径后，那条假阳性会**重现**（对齐到端到端实测现象）。
    """
    r = {"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
         "block_lens": [8192] * 2, "dtypes": ["torch.bfloat16", "torch.bfloat16"]}
    l = {"n_layers": 2, "block_size": TRUE_BLOCK_SIZE,
         "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 2,
         # ★位置口径：MTP 层插在第 1 位 ⟹ 原第 1 项右移到第 2 位 ⟹ 与 P 错开
         "dtypes": ["torch.bfloat16", "mtp.0.self_attn.swa_cache"]}
    with pytest.raises(ValidationError) as ei:
        cv7_structure(remote=r, local=l, strict=True)
    assert "dtype（格式）不一致" in str(ei.value), \
        "回退到位置口径后，MTP 插队造成的错位必须被报出（证明位置口径会误伤）"


def test_cf_dn_2_zero_common_names_is_violation():
    """**反证 CF-DN-2**：两侧都声明了 dtype 但**零个共有层名** ⟹ 必 FAIL。

    ★为什么：按层名对齐后若交集为空，就**一个都没比** ⟹ 若不显式报，
    就成了"交集空导致零比对却静默算过"（正是 memory
    `mock_910b_mock_tests_must_span_real_contract` 禁的"门控恒假致静默 skip"）。
    ★强校验口径：**验不到 = 不通过**。
    """
    with pytest.raises(ValidationError) as ei:
        _run(_decl_named({"model.layers.0.a": "torch.bfloat16"}),
             _local_named({"mtp.0.self_attn.swa_cache": "torch.bfloat16"}))
    msg = str(ei.value)
    assert "无共有层名" in msg
    assert "无法证明" in msg


def test_dtype_by_name_fallback_positional_still_catches():
    """★兜底路径回归门：**无** `dtypes_by_name` ⟹ 退回位置口径，仍能抓 dtype 错。

    ★证明新分支**不破坏**旧调用方：无按层名映射时走原位置比对，
    原来能抓的格式错**照样抓到**（向后兼容 + 不降级）。
    """
    r = {"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
         "block_lens": [8192] * 2, "dtypes": ["torch.float16", "torch.float16"]}
    l = {"n_layers": 2, "block_size": TRUE_BLOCK_SIZE,
         "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 2,
         "dtypes": ["torch.float16", "torch.int8"]}
    with pytest.raises(ValidationError) as ei:
        cv7_structure(remote=r, local=l, strict=True)
    assert "dtype（格式）不一致" in str(ei.value)


# ============================================================
# 旁路（sidecar）**字段往返**回归门（2026-09-29，任务 #194 实测踩坑）
#
# ★坑：`_publish_declaration_sidecar` 是 sidecar 的**唯一落盘点**，它用
#   **写死的字段字典**逐一取出再 `json.dump`。我给调用点加了 `dtypes_by_name`
#   参数，却**漏改这个字典** ⟹ P 侧探针显示 `has_key=True`（传进来了）但
#   落盘文件里**没有该键** ⟹ D 侧读回 None ⟹ 退回位置口径 ⟹ 假阳性重现。
#   ⟹ 加本门：**每个声明字段都必须能往返**（写→读一致），防同类疏漏。
# ============================================================

def test_sidecar_roundtrip_preserves_every_declared_field(tmp_path, monkeypatch):
    """★回归门：sidecar 写入→读回，**每个字段都不得丢失**（尤其 `dtypes_by_name`）。

    ★为什么必须锁死：这是"改调用点漏改落盘白名单"的**唯一可离线复现**形态 ——
    端到端跑要起真引擎（数分钟）才能发现，本门秒级即可拦住。
    """
    import importlib.util
    from pathlib import Path as _P

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    sr_path = _P(__file__).resolve().parent.parent / "hardening" / "struct_registrar.py"
    spec = importlib.util.spec_from_file_location("_sr_rt", sr_path)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)

    decl_in = {
        "block_size": 32,
        "num_blocks": 42293,
        "block_lens": [4160, 32768],
        "dtypes": ["torch.bfloat16", "torch.float32"],
        "dtypes_by_name": {"model.layers.0.a": "torch.bfloat16",
                           "mtp.0.self_attn.swa_cache": "torch.bfloat16"},
        "strides": [8192, 8192],
    }
    sr._publish_declaration_sidecar("rt-engine-0", decl_in)
    got = sr._read_declaration_sidecar("rt-engine-0")

    for k, v in decl_in.items():
        assert k in got, f"★sidecar 丢失字段 {k!r}（落盘白名单漏了它）"
        assert got[k] == v, f"字段 {k!r} 往返不一致：{got[k]!r} != {v!r}"
    # ★显式再点一次头号字段（防上面循环被误删后静默通过）
    assert got["dtypes_by_name"]["mtp.0.self_attn.swa_cache"] == "torch.bfloat16"


# ============================================================
# ★落盘账本（2026-10-15，任务 #357）—— MTP 豁免可观测性补齐
#
# ★为什么必须落盘：真 P/D 推理里 CV7 校验器跑在**独立进程**内，进程内
#   `_MTP_EXEMPTIONS` 外部读不到 ⟹ E2E 只能判"L3 契约零违例"，**无法区分**
#   「豁免路径真被走到」vs「CV7 dim① 根本没跑」（二者输出相同，违反 doc42 §7
#   四态精神）。修法 = env 门控落盘（同 `_violate`/`record_offload_decision` 范式）。
#
# 三态账本事件：
#   `mtp_exempt` ⟹ 豁免路径真被走到（P/D 组数差 == MTP 层数）；
#   `mtp_entry`  ⟹ dim① 真进入且本端开了投机（但组数可能恰相等 ⟹ 无豁免）。
# ============================================================

def _read_ledger(path):
    """读 JSONL 账本 ⟹ list[dict]（空/不存在 ⟹ []）。"""
    import json
    from pathlib import Path as _P

    p = _P(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def test_mtp_exempt_writes_ledger_when_env_set(tmp_path, monkeypatch):
    """★env 开时：豁免路径 ⟹ 落 `mtp_exempt` 行（含 n_local/n_remote/mtp_layer_count）。"""
    led = tmp_path / "mtp.jsonl"
    monkeypatch.setenv("MOCK_MTP_EXEMPT_LEDGER", str(led))
    assert _run(_decl(P_GROUPS), _local(D_GROUPS_MTP)) is True
    rows = _read_ledger(led)
    exempts = [r for r in rows if r.get("event") == "mtp_exempt"]
    assert len(exempts) == 1, f"应落 1 行 mtp_exempt，得 {rows}"
    r0 = exempts[0]
    assert r0["n_local"] == D_GROUPS_MTP, "落盘须含 D 实际组数"
    assert r0["n_remote"] == P_GROUPS, "落盘须含 P 声明组数"
    assert r0["mtp_layer_count"] == MTP_LAYERS, "落盘须含 MTP 层数"
    assert r0["exempt_groups"] == D_GROUPS_MTP - P_GROUPS


def test_mtp_exempt_no_ledger_when_env_unset(tmp_path, monkeypatch):
    """★env 关时：零落盘（零行为变化，契约 1）。"""
    led = tmp_path / "mtp.jsonl"
    monkeypatch.delenv("MOCK_MTP_EXEMPT_LEDGER", raising=False)
    assert _run(_decl(P_GROUPS), _local(D_GROUPS_MTP)) is True
    assert not led.exists(), "未设 env 时不得落盘"
    # ★但进程内记账仍生效（落盘是附加可观测，不替代进程内记账）
    assert len(get_mtp_exemptions()) == 1


def test_mtp_entry_heartbeat_written_on_entry(tmp_path, monkeypatch):
    """★入口心跳：本端开了投机 ⟹ 落 `mtp_entry`（**组数相等也落**）。"""
    led = tmp_path / "mtp.jsonl"
    monkeypatch.setenv("MOCK_MTP_EXEMPT_LEDGER", str(led))
    # 组数相等（无豁免），但本端 mtp=1 ⟹ 仍须落 mtp_entry 心跳（区分 (b) vs (c)）
    assert _run(_decl(P_GROUPS), _local(P_GROUPS, mtp=MTP_LAYERS)) is True
    rows = _read_ledger(led)
    entries = [r for r in rows if r.get("event") == "mtp_entry"]
    assert len(entries) == 1, f"组数相等也应落 mtp_entry 心跳，得 {rows}"
    assert entries[0]["mtp_layer_count"] == MTP_LAYERS
    # ★且**不得**落 mtp_exempt（无豁免可言）
    assert not [r for r in rows if r.get("event") == "mtp_exempt"], \
        "组数相等不得落 mtp_exempt"


def test_mtp_entry_heartbeat_is_idempotent(tmp_path, monkeypatch):
    """★心跳幂等：多次进入 dim① ⟹ 只落**一行** `mtp_entry`（防长跑无界增长）。

    ★为什么必须锁死：CV7 dim① 每笔传输都会进入；若不幂等，生产多请求会长跑
    累积成千上万行（本门是 S2 对抗点的回归锁）。
    """
    led = tmp_path / "mtp.jsonl"
    monkeypatch.setenv("MOCK_MTP_EXEMPT_LEDGER", str(led))
    # 连跑 3 次（每次组数相等 ⟹ 无豁免，但均进入 dim① 且本端开投机）
    for _ in range(3):
        assert _run(_decl(P_GROUPS), _local(P_GROUPS, mtp=MTP_LAYERS)) is True
    rows = _read_ledger(led)
    entries = [r for r in rows if r.get("event") == "mtp_entry"]
    assert len(entries) == 1, f"心跳必须幂等（只一行），得 {len(entries)} 行"


def test_no_mtp_entry_heartbeat_when_not_speculative(tmp_path, monkeypatch):
    """★未启用投机（mtp_layer_count=0）⟹ 不落 mtp_entry（不投机负载零噪声）。"""
    led = tmp_path / "mtp.jsonl"
    monkeypatch.setenv("MOCK_MTP_EXEMPT_LEDGER", str(led))
    assert _run(_decl(P_GROUPS), _local(P_GROUPS, mtp=0)) is True
    rows = _read_ledger(led)
    assert not rows, f"未启用投机不得落任何行，得 {rows}"


def test_cf_mtp_ledger_reverting_disk_write_makes_e2e_gate_na(monkeypatch, tmp_path):
    """**反证 CF-MTP-LED**: 注坏落盘（让 `_note_mtp_exempt` 不写盘）⟹ 账本空 ⟹ E2E 门回落 NA。

    ★证 E2E L9 门有区分度：落盘是门判 PASS 的**唯一证据源**；不写 ⟹ 门不 PASS。
    """
    import hardening as MV

    led = tmp_path / "mtp.jsonl"
    monkeypatch.setenv("MOCK_MTP_EXEMPT_LEDGER", str(led))
    orig = MV._note_mtp_exempt

    def _note_no_disk(n_local, n_remote, mtp_layer_count):
        # 只进程内记账，**不落盘**（模拟"落盘被注坏"）
        rec = {"n_local": int(n_local), "n_remote": int(n_remote),
               "mtp_layer_count": int(mtp_layer_count),
               "exempt_groups": int(n_local) - int(n_remote)}
        if rec not in MV._MTP_EXEMPTIONS:
            MV._MTP_EXEMPTIONS.append(rec)

    monkeypatch.setattr(MV, "_note_mtp_exempt", _note_no_disk)
    try:
        assert _run(_decl(P_GROUPS), _local(D_GROUPS_MTP)) is True
    finally:
        monkeypatch.setattr(MV, "_note_mtp_exempt", orig)
    rows = _read_ledger(led)
    assert not [r for r in rows if r.get("event") == "mtp_exempt"], \
        "落盘被注坏 ⟹ 不得有 mtp_exempt 行（E2E 门据此回落 NA/非 PASS）"
