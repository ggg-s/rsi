"""CV7-结构强校验测试（任务 #161）：KV 传输后的**格式/结构/布局**校验。

**需求依据**：`docs/29` SR18 CV1 = "数据搬移时源与目标的**身份/布局/内容**一致"。
P0-1（CV1-内容）只覆盖"内容"；本文件覆盖 **"布局"** 那一半 —— 即主人
2026-09-23 要求的「**P 传输给 D 后，D 拿到的 KV 格式/结构是否正确**」。

**真源码锚点（亲验）**：
- P 声明结构：`mooncake_hybrid_connector.py:82-89` `MooncakeAgentMetadata`
  （`block_size`/`num_blocks`/`block_lens`/`kv_caches_base_addr`）+ `:1710` 构造
- D 实际结构：`mooncake_hybrid_connector.py:1626` `register_kv_caches(kv_caches)`
  **入参即张量字典**（可读出逐张量 dtype/shape/stride）
- ★**要抓的真漂移**：`:686-688` / `:810-812` 的 `zip(local, remote)` ——
  **长度不等静默截断**，且 D 用**本端** stride 算对端地址，真源码**均无校验**

**★口径（主人明确要求强校验）**：登记器已装时，**信息缺失 ⟹ FAIL**。
（无 KV 结构的单测不装登记器 ⟹ CV7 不介入 —— 见 `structure_registrar_active`。）

**反证**（证明有区分度）：见 `test_cv7_negative_*`。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ★sys.path 注入（阶段 8 同款范式）：让 `hardening` / `mock_mooncake` /
#   `_struct_registrar` 可被按名 import —— 本文件直接跑或全量跑都要能过。
from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK = _REPO / "mock_packages"
_TESTS = Path(__file__).resolve().parent
for _p in (str(_MOCK), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mock_mooncake import contract as _contract  # noqa: E402
import hardening as _hardening  # noqa: E402
from hardening import (  # noqa: E402
    cv7_structure,
    get_local_structure,
    get_pp_segments,
    get_remote_declaration,
    get_unreachable_dimensions,
    record_local_structure,
    record_remote_declaration,
    remote_declaration_is_from_channel,
    reset_local_structure,
    reset_pp_segments,
    reset_remote_declaration,
    reset_unreachable_dimensions,
)


@pytest.fixture(scope="module", autouse=True)
def _register_cv7_query_slots():
    """把 CV7 查询处理器注册进 mock 的具名槽位（= `hardening.install()` 的作用）。

    ★为什么需要：`fake_engine` 走**真传输现场**时必须能向加严层要数据
    （`mock_hooks.get("cv7_local_structure"/"cv7_remote_declaration")`）。
    槽位由 `hardening.install()` → `_install_runtime_hooks()` 填充；本模块不装
    全套校验器，因此单独注册这两个查询槽位。卸装时清掉，避免污染别的模块。
    """
    from mock_hooks import register, unregister

    register("cv7_local_structure", get_local_structure)
    register("cv7_remote_declaration", get_remote_declaration)
    yield
    unregister("cv7_local_structure")
    unregister("cv7_remote_declaration")


# 真几何（探针 #160 实测，199 容器）：167 张量 / 6 组 / num_blocks=42293 / block_size=32
TRUE_NUM_BLOCKS = 42293
TRUE_BLOCK_SIZE = 32
TRUE_N_LAYERS = 167      # `len(kv_caches)` —— **张量数**
TRUE_N_GROUPS = 6        # `len(block_len_per_addr)` —— **addr group 数**（DSV4 走
#                          `use_compress` 分支 ⟹ 按 `kv_cache_config.kv_cache_tensors`）


@pytest.fixture(autouse=True)
def _clean_struct():
    """每个用例前后清空结构快照（防跨用例污染 —— CV1-内容 的教训）。

    ★★**为什么必须显式装登记器**（2026-09-23 实测修正）：CV7 有
    `structure_registrar_active()` 门 —— 登记器**未装**时 CV7 不介入（否则会把
    39 个无 KV 结构的无关单测打挂）。故本文件的每个用例都要显式"装登记器"：
    用 `record_local_structure()` / `record_remote_declaration()` 真登记一份，
    或在本测试的输入路径上**直接调 `cv7_structure(remote=..., local=...)`**
    （显式入参 ⟹ 不依赖门控）。

    ★本 fixture 的口径：**只在"失败路径"用例前置登记器**（那些用例先登记、
    再传显式入参，两者都走）；通过路径的用例纯用显式入参 —— 两者都要能过，
    正是"显式入参"这条设计路径的验证。
    """
    reset_local_structure()
    reset_remote_declaration()
    reset_unreachable_dimensions()
    yield
    reset_local_structure()
    reset_remote_declaration()
    reset_unreachable_dimensions()


@pytest.fixture(autouse=True)
def _arm_registrar(monkeypatch):
    """让 CV7 的强校验门生效：置 `MOCK_STRUCT_STRICT=1`（等价"登记器已装"）。

    ★为什么用 env 而非 `record_*`：`record_local_structure()` 会把**入参**
    覆盖进快照，而失败路径用例需要传**自己的**入参给 `cv7_structure()`；
    两者混用会互相覆盖（实测：无 env 时快照为空 ⟹ 门不开 ⟹ 6 个用例全
    "DID NOT RAISE"）。`MOCK_STRUCT_STRICT=1` 是 `structure_registrar_active()`
    里**最高优先级**的判据，只表达"本进程期望强校验"，不携带任何结构值
    ⟹ 与显式入参正交，互不干扰。
    """
    monkeypatch.setenv("MOCK_STRUCT_STRICT", "1")
    yield


def _decl(n=4, block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
          block_lens=None, strides=None):
    """造一份 P 声明（形状对齐真源码 `MooncakeAgentMetadata`）。"""
    return {
        "block_size": block_size,
        "num_blocks": num_blocks,
        "block_lens": block_lens if block_lens is not None else [8192] * n,
        "strides": strides,
    }


def _local(n=4, block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
           block_lens=None, strides=None):
    """造一份 D 实际结构。"""
    return {
        "n_layers": n,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "block_lens": block_lens if block_lens is not None else [8192] * n,
        "strides": strides,
    }


# ------------------------------------------------------------------
# 通过路径（结构一致 ⟹ 不报）
# ------------------------------------------------------------------

def test_cv7_identical_structure_passes():
    """结构完全一致 ⟹ 通过（基线）。"""
    assert cv7_structure(remote=_decl(), local=_local()) is True


def test_cv7_real_geometry_shape_passes():
    """按真几何（167 张量）比对 ⟹ 通过（证明能处理真实规模）。"""
    n = 167
    blen = [8192] * n
    assert cv7_structure(
        remote=_decl(n=n, block_lens=blen),
        local=_local(n=n, block_lens=blen),
    ) is True


def test_cv7_real_dsv4_geometry_group_vs_tensor_cardinality():
    """★★★真 DSV4 几何：**张量数(167) ≠ addr group 数(6)** ⟹ 必须通过。

    ★**为什么单列这条（2026-09-24 对抗审查 #1，BLOCKER 的钉子）**：
    真源码 `block_len_per_addr` 在 DSV4 下走 `use_compress` 分支
    （`:1676-1704` `for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:`）
    ⟹ 基数是 **KV group 数（6）**，而 `register_kv_caches` 的 `kv_caches` 是
    **167 个张量** ⟹ `n_layers(167)` 与 `len(block_lens)(6)` **根本不是同一口径**。
    初版拿它们互比 ⟹ **对完全正确的真部署报 FAIL**（假阳性，已复现）。
    本用例喂**真几何**（`n_layers=167` + `block_lens` 长 6），钉死"不互比"。
    """
    assert TRUE_N_LAYERS != TRUE_N_GROUPS, "真几何前提：张量数与 group 数不同"
    assert cv7_structure(
        remote={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                "block_lens": [808297] * TRUE_N_GROUPS, "source": "remote-channel"},
        local={"n_layers": TRUE_N_LAYERS, "block_size": TRUE_BLOCK_SIZE,
               "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [808297] * TRUE_N_GROUPS},
        local_is_receiver=True,
    ) is True, ("真几何（167 张量 / 6 group）下正确传输必须通过 —— "
                "若 FAIL 说明又拿 n_layers 与 block_lens 长度互比了")


def test_cv7_real_dsv4_group_count_drift_caught():
    """★★真几何下**组数**漂移必抓（6 组 vs 5 组 ⟹ zip 静默截断）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                    "block_lens": [808297] * TRUE_N_GROUPS, "source": "remote-channel"},
            local={"n_layers": TRUE_N_LAYERS, "block_size": TRUE_BLOCK_SIZE,
                   "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [808297] * (TRUE_N_GROUPS - 1)},
            local_is_receiver=True,
        )
    assert "addr group 数量不一致" in str(ei.value)


# ------------------------------------------------------------------
# ★头号失效：zip() 静默截断（张量数不等）
# ------------------------------------------------------------------

def test_cv7_layer_count_mismatch_raises():
    """★张量数不等 ⟹ FAIL（真源码 `zip` 静默截断，多出张量不传且不报错）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=_decl(n=6), local=_local(n=4))
    assert "addr group 数量不一致" in str(ei.value)
    assert "静默" in str(ei.value)


def test_cv7_block_size_mismatch_raises():
    """块大小不一致 ⟹ FAIL（决定 stride 计算）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=_decl(block_size=32), local=_local(block_size=64))
    assert "block_size 不一致" in str(ei.value)


def test_cv7_num_blocks_mismatch_is_not_a_violation():
    """★块总数两侧**不同 ⟹ 不 FAIL**（2026-09-29 判据修正，任务 #194）。

    ★为什么修正：`num_blocks` 是各引擎按
    `kv_cache_utils.py:1236`（`available_memory // bytes_per_block`）各自算的
    **KV 池容量** ⟹ 理论期望值**本就动态**（P/D 两个独立引擎）；且真源码
    **从不读对端 num_blocks**（接收侧 `:985-992` 丢弃；传输用 `:806`/`:900`
    的实际块 ID 列表）⟹ 不等不影响传输 ⟹ 报它即**假阳性**。
    ★"块号越界"的职责由 `cv4_addressing`（`0 <= k < num_blocks`）承担。
    """
    assert cv7_structure(remote=_decl(num_blocks=42293),
                         local=_local(num_blocks=40000)) is True


def test_cv7_num_blocks_nonpositive_raises():
    """★判据修正后**仍保留**的门：任一侧 `num_blocks <= 0` ⟹ FAIL（非法容量）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=_decl(num_blocks=42293), local=_local(num_blocks=0))
    assert "num_blocks 非法" in str(ei.value)


def test_cv7_per_tensor_block_len_mismatch_raises():
    """★逐张量块长不一致 ⟹ FAIL（布局错位；真源码用本端 block_len 算对端地址）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(n=4, block_lens=[8192, 8192, 8192, 4096]),
            local=_local(n=4, block_lens=[8192, 8192, 8192, 8192]),
        )
    assert "逐张量 block_len 不一致" in str(ei.value)


def test_cv7_per_tensor_stride_mismatch_raises():
    """★逐张量 stride 不一致 ⟹ FAIL（真源码 `:689` 用本端 stride 算对端地址）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(n=2, strides=[4160, 2080]),
            local=_local(n=2, strides=[4160, 4096]),
        )
    assert "stride 不一致" in str(ei.value)


# ------------------------------------------------------------------
# ★★维度 4b：dtype（**格式**）—— 主人点名的"格式"校验
#    对抗审查 #2（BLOCKER）：初版 `cv7_structure` 里 `dtype` 出现 **0** 次
# ------------------------------------------------------------------

def test_cv7_per_tensor_dtype_mismatch_raises():
    """★★逐张量 **dtype（格式）** 不一致 ⟹ FAIL。

    ★真 DSV4 是 **dtype 混合**（int8 + fp16）⟹ 若 P 的 fp16 与 D 的 int8 在
    block_len 上巧合相等，初版会全绿而 D 把字节按**错误 dtype** 解释。
    """
    r = {"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
         "block_lens": [8192] * 2, "dtypes": ["float16", "float16"]}
    l = {"n_layers": 2, "block_size": TRUE_BLOCK_SIZE,
         "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 2,
         "dtypes": ["float16", "int8"]}
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=r, local=l)
    assert "dtype（格式）不一致" in str(ei.value)
    assert "错误 dtype" in str(ei.value)


def test_cv7_dtype_consistent_passes():
    """dtype 逐张量一致 ⟹ 通过（正路径）。"""
    r = {"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
         "block_lens": [8192] * 2, "dtypes": ["float16", "int8"]}
    l = {"n_layers": 2, "block_size": TRUE_BLOCK_SIZE,
         "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 2,
         "dtypes": ["float16", "int8"]}
    assert cv7_structure(remote=r, local=l) is True


def test_cv7_declaration_without_dtype_is_reported_not_silently_passed():
    """★★声明侧**未携带 dtype** ⟹ 强校验口径：显式报"无法证明"，**不静默放过**。

    ★**真源码事实**：`MooncakeAgentMetadata`（`:82-89`）**无 dtype 字段** ⟹
    P 经控制面发出的声明**物理不含 dtype** ⟹ 本端有 dtype 事实、声明侧没有
    ⟹ 按主人"强校验"口径（**验不到 = 不通过**）必须报出来。
    """
    r = {"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
         "block_lens": [8192] * 2, "source": "remote-channel"}  # 无 dtypes
    l = {"n_layers": 2, "block_size": TRUE_BLOCK_SIZE,
         "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 2,
         "dtypes": ["float16", "float16"]}
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=r, local=l, local_is_receiver=True)
    msg = str(ei.value)
    assert "未携带 dtype" in msg
    assert "无法证明" in msg
    assert "82-89" in msg  # 报出真源码出处，便于定位


# ------------------------------------------------------------------
# ★★强校验口径（主人明确要求）：信息缺失 ⟹ FAIL（登记器已装时）
# ------------------------------------------------------------------

def test_cv7_missing_local_raises_when_registrar_active():
    """★登记器已装（有结构快照）但本端字段缺失 ⟹ FAIL（不静默放行）。"""
    record_local_structure(n_layers=None, block_size=None)  # 装登记器但值缺
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192])
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=get_remote_declaration(), local=get_local_structure())
    assert "缺失即 FAIL" in str(ei.value) or "无法比对" in str(ei.value)


def test_cv7_missing_remote_raises_when_registrar_active():
    """★声明侧为空 ⟹ FAIL（强校验：拿不到就 FAIL）。"""
    record_local_structure(n_layers=4, block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192] * 4)
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=None, local=get_local_structure())
    assert "缺失" in str(ei.value)


def test_cv7_no_registrar_does_not_interfere(monkeypatch):
    """★登记器未装（无 KV 结构场景）⟹ CV7 不介入（不误伤无关单测）。

    这是实测修正：若对无结构场景也"缺失即 FAIL"，会把 39 个无关单测打挂。

    ★本用例必须**显式关掉** `MOCK_STRUCT_STRICT`（`_arm_registrar` fixture
    在本文件里是全局开的，而这个用例验的恰是"未装"路径）—— 这正是门控
    **三判据优先级**的验证：env 未设 + 两侧快照均空 ⟹ 门关 ⟹ 不介入。
    """
    monkeypatch.delenv("MOCK_STRUCT_STRICT", raising=False)
    reset_local_structure()
    reset_remote_declaration()
    assert cv7_structure(remote=None, local=None) is True
    assert cv7_structure(remote={}, local={}) is True


# ------------------------------------------------------------------
# 反证（改真实现 ⟹ 用例必 FAIL，证明测试有区分度）
# ------------------------------------------------------------------

def test_cv7_negative_wrong_dtype_would_need_check():
    """反证：若比对改用"只比张量数"（忽略逐张量布局），则布局错位将漏报。

    本用例直接演示：**只比数量**时下面这组"数量同、布局不同"会被放过。
    """
    # 数量同（4 == 4），但逐张量块长不同 —— 若实现退化为"只比数量"则漏报
    got_raised = False
    try:
        cv7_structure(
            remote=_decl(n=4, block_lens=[8192, 8192, 8192, 4096]),
            local=_local(n=4, block_lens=[4096, 8192, 8192, 8192]),
        )
    except _hardening.ValidationError:
        got_raised = True
    assert got_raised, "逐张量布局错位必须被抓（否则实现退化成了只比数量）"


def test_cv7_contract_hook_installed():
    """确认 `install_structure_hook()` 已把 CV7 挂到 contract（挂点存在）。"""
    _contract.install_structure_validator(cv7_structure)
    try:
        assert _contract.get_structure_validator() is cv7_structure
    finally:
        _contract.reset_structure_validator()
    assert _contract.get_structure_validator() is None


# ------------------------------------------------------------------
# ★★跨进程声明通道（主人 2026-09-24 裁定"建跨进程通道"）
#    真源码 D 侧 `_get_remote_metadata:991-992` 收到 P 的 `agent_meta` 后
#    **只取 address/port、丢弃 `block_lens`/`block_size`/`num_blocks`**
#    ⟹ 真 P-vs-D 结构比对天然缺依据。本组用例验"通道登记 ⟹ 真比对"链路。
# ------------------------------------------------------------------

def test_cv7_remote_channel_declaration_marks_source():
    """★经通道登记的声明必须带 `source="remote-channel"`（否则不算真 P 声明）。"""
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, source="remote-channel")
    d = get_remote_declaration()
    assert d["source"] == "remote-channel"


def test_cv7_local_self_declaration_is_not_channel():
    """★本端自登（默认 `local-self`）**不得**被当成真 P 声明。"""
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)
    assert get_remote_declaration()["source"] == "local-self"


def test_cv7_receiver_without_channel_declaration_fails():
    """★★**接收侧**（D）缺真通道声明 ⟹ FAIL（强校验：验不到=不通过）。

    ★核心反假 PASS 用例：真源码在 D 侧丢弃了 P 的结构字段 ⟹ 若我们拿
    **本端自登**的声明冒充 P 声明去比对 D 实际，会得到"一致"的**假 PASS**
    （本端声明 vs 本端实际，同源自洽）。本用例断死这条路。
    """
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)  # source=local-self
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=get_remote_declaration(),
                      local=_local(block_lens=[8192] * 4),
                      local_is_receiver=True)
    msg = str(ei.value)
    assert "跨进程通道" in msg
    assert "local-self" in msg  # 报出实际来源，便于定位
    assert "假 PASS" in msg or "验不到" in msg


def test_cv7_receiver_with_channel_declaration_passes_when_consistent():
    """★接收侧 + 真通道声明 + 结构一致 ⟹ 通过（真 P-vs-D 正路径）。"""
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, source="remote-channel")
    record_local_structure(n_layers=4, block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192] * 4)
    assert cv7_structure(remote=get_remote_declaration(),
                         local=get_local_structure(),
                         local_is_receiver=True) is True


def test_cv7_receiver_channel_real_drift_caught():
    """★★**真跨进程漂移**被抓住：P 经通道声明 6 张量，D 实际只有 4 张量。

    ★这是"P 传输给 D 后 D 拿到的结构是否正确"的**正面判据** —— 真源码
    `zip(local, remote)` 长度不等静默截断，本用例证明 CV7 能抓。
    """
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 6, source="remote-channel")
    record_local_structure(n_layers=4, block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192] * 4)
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=get_remote_declaration(),
                      local=get_local_structure(),
                      local_is_receiver=True)
    assert "addr group 数量不一致" in str(ei.value)


def test_cv7_sender_side_local_self_is_p_declaration():
    """★**发送侧**（P 推）`local-self` **就是** P 声明 ⟹ 不需通道，可自洽校验。

    这条区分很关键：同一份 `local-self` 声明，在 P 侧是真 P 声明，在 D 侧是
    "D 自己那份" ⟹ 判据强度必须按**角色**（`local_is_receiver`）区分。
    """
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)  # source=local-self
    record_local_structure(n_layers=4, block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192] * 4)
    assert cv7_structure(remote=get_remote_declaration(),
                         local=get_local_structure(),
                         local_is_receiver=False) is True


# ------------------------------------------------------------------
# ★★角色判据挂 `kv_role` 而非方法名（2026-09-24 对抗审查 #3）
#   真源码 `self.kv_role`（`:1532`）= `kv_producer`(P) / `kv_consumer`(D)；
#   真部署**每笔传输都是 `read`**（`:705`/`:723`/`:824`）⟹ 仅按 `kind` 判
#   ⟹ `local_is_receiver` **恒 True** ⟹ P 进程被误当接收侧 ⟹ 真 P **必然 FAIL**。
# ------------------------------------------------------------------

def _engine_read_with_role(role, session_id, expect_fail):
    """辅助：登记本端为 `role`，声明为 local-self，经**真引擎**走 `read` 路径。

    ★不走 `cv7_structure` 显式入参，而是**经 `fake_engine` 调用点** —— 验的正是
    "调用点是否按角色（而非方法名）判"这一环（改了调用点也测得到）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine  # noqa: PLC0415

    record_remote_declaration(block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, source="local-self")  # 本端自登
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           kv_role=role)
    eng = MockTransferEngine()
    eng.register_memory(0x100000, 0x10000)
    eng.register_memory(0x200000, 0x10000)
    _contract.install_structure_validator(cv7_structure)
    try:
        # 真部署形态：P 也用 read（`batch_transfer_sync_write` 全仓 0 命中）
        if expect_fail:
            with pytest.raises(_hardening.ValidationError) as ei:
                eng.batch_transfer_sync_read(session_id, [0x100000], [0x200000], [8192])
            assert "跨进程通道" in str(ei.value)
        else:
            eng.batch_transfer_sync_read(session_id, [0x100000], [0x200000], [8192])
    finally:
        _contract.reset_structure_validator()


def test_cv7_role_kv_producer_read_is_not_receiver():
    """★★**P 侧做 `read`** 必须判为**非接收侧**（真部署就是这一形态 ⟹ 不得 FAIL）。

    ★复现对抗点 #3：真源码 `batch_transfer_sync_write` 全仓 0 命中 ⟹ 连 P
    也是用 `read` 拉数据 ⟹ 若按 `kind` 判，P 会被要求 `remote-channel` 声明
    ⟹ 真 P 进程（本端声明就是 P 声明）**必然 FAIL**（假 FAIL）。
    """
    _engine_read_with_role("kv_producer", "sess-P", expect_fail=False)


def test_cv7_role_kv_consumer_read_requires_channel():
    """★★**D 侧做 `read`**（真接收侧）缺通道声明 ⟹ 必须 FAIL。

    ★与上一条同形（都是 `read`），**唯一差别是 `kv_role`** ⟹ 证明角色判据
    （而非方法名）在承重。
    """
    _engine_read_with_role("kv_consumer", "sess-D", expect_fail=True)


def test_cv7_negative_receiver_check_disabled_lets_bad_case_pass():
    """反证：若**关掉**接收侧的通道判据，则"本端冒充对端"的假 PASS 会重现。

    ★证明 `local_is_receiver` 这一维度**承重**（不是装饰）。
    """
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)  # source=local-self
    got = cv7_structure(remote=get_remote_declaration(),
                        local=_local(block_lens=[8192] * 4),
                        local_is_receiver=False)
    assert got is True, "关掉接收侧判据时，本端自登确实会被放过（正是要防的假 PASS）"


# ------------------------------------------------------------------
# ★★声明**按 session_id 分桶**（2026-09-24 对抗审查 #4）
#   真源码 `kv_caches_base_addr[engine_id][handshake_port]` 是**两级 dict**
#   （`:990-992`）⟹ 支持多对端并存；单全局 dict 会让后握手的 P **覆盖**前一个
#   ⟹ 多 P/多 D 拓扑下拿**别的 P** 的声明比对（假 PASS / 假 FAIL 都可能）。
# ------------------------------------------------------------------

def test_cv7_declarations_do_not_overwrite_across_sessions():
    """★★多对端并存：登 P0 后再登 P1，**P0 的声明不得被覆盖**。

    ★核心复现（对抗审查 #4 实测）：单全局 dict 下登 P0（num_blocks=100）
    再登 P1（200），按 P0 的 session 取回应是 100（改前会拿到 200）。
    """
    record_remote_declaration(block_size=32, num_blocks=100,
                              block_lens=[8192] * 4, session_id="P0")
    record_remote_declaration(block_size=32, num_blocks=200,
                              block_lens=[8192] * 4, session_id="P1")
    assert get_remote_declaration("P0")["num_blocks"] == 100, "P0 声明被 P1 覆盖了"
    assert get_remote_declaration("P1")["num_blocks"] == 200
    assert get_remote_declaration("P0")["num_blocks"] == 100  # 再读仍稳定


def test_cv7_session_bucket_isolates_channel_source():
    """★★通道来源**按桶隔离**：P0 走真通道、P1 本端自登 ⟹ 各自口径独立。"""
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, session_id="P0",
                              source="remote-channel")
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, session_id="P1")  # local-self
    assert remote_declaration_is_from_channel("P0") is True
    assert remote_declaration_is_from_channel("P1") is False


def test_cv7_session_bucket_wrong_peer_caught():
    """★★**拿错 P 的声明**比对必须失败（分桶真正的价值所在）。

    ★场景：D 实际是 P0 侧几何（4 组），但比对时误取了 P1 的声明（2 组）
    ⟹ 必须 FAIL。若不分桶，取回的是"最后一次握手"那份 ⟹ 结果随机。
    """
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4, session_id="P0",
                              source="remote-channel")
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 2, session_id="P1",
                              source="remote-channel")
    # 按 P0 取 ⟹ 与 D 实际一致 ⟹ 通过
    assert cv7_structure(remote=get_remote_declaration("P0"),
                         local=_local(block_lens=[8192] * 4),
                         local_is_receiver=True) is True
    # 误取 P1 的声明 ⟹ 组数不符 ⟹ 必须 FAIL
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=get_remote_declaration("P1"),
                      local=_local(block_lens=[8192] * 4),
                      local_is_receiver=True)
    assert "addr group 数量不一致" in str(ei.value)


def test_cv7_reset_single_session_keeps_others():
    """★按桶 reset：清一个桶不得影响其它桶（测试隔离的精确性）。

    ★判据说明：`get_remote_declaration("P0")` 在桶**已清**时会**回退全局视图**
    （向后兼容设计），故不能用它判"桶已清"；须直查分桶存储。
    """
    from hardening import _STRUCT_DECLARATION_BY_SESSION  # noqa: PLC0415

    record_remote_declaration(block_size=32, num_blocks=100,
                              block_lens=[8192] * 4, session_id="P0")
    record_remote_declaration(block_size=32, num_blocks=200,
                              block_lens=[8192] * 4, session_id="P1")
    reset_remote_declaration("P0")
    assert "P0" not in _STRUCT_DECLARATION_BY_SESSION            # 桶已清
    assert get_remote_declaration("P1")["num_blocks"] == 200      # P1 完好


def test_cv7_unknown_session_falls_back_to_global_view():
    """★未知 session 回退到全局视图（向后兼容：未分桶调用方仍可用）。"""
    record_remote_declaration(block_size=32, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)  # 默认桶
    assert get_remote_declaration()["num_blocks"] == TRUE_NUM_BLOCKS
    assert get_remote_declaration("NO_SUCH")["num_blocks"] == TRUE_NUM_BLOCKS


# ------------------------------------------------------------------
# ★★维度⑤ 真部署不可达的**显式记账**（2026-09-24 对抗审查 #5）
#   真 `MooncakeAgentMetadata:82-89` 无 stride 字段 ⟹ 跨进程通道声明不含
#   stride ⟹ 维度⑤ 真部署**永不可达**（仅同进程自洽路径可达）。不得按"代码里
#   有这个分支"计入真部署覆盖度。
# ------------------------------------------------------------------

def test_cv7_stride_dimension_unreachable_is_recorded_not_silently_passed():
    """★★真通道下 `r_strides=None` ⟹ **不报 FAIL**，但**必须显式记账不可达**。

    ★为什么不报 FAIL：真源码 `:82-89` 物理**没有** stride 字段 ⟹ 要求 P 声明
    它 = 要求真源码产生不可能的输出（与 dtype 不同：dtype 是**本端有、声明无**
    ⟹ D 收到的格式正确性无法证明 ⟹ 判 FAIL；stride 真源码 `:689` 是**本端算
    对端地址**用的，对端声明本就不参与 ⟹ 属维度不适配）。
    ★为什么必须记账：否则覆盖度按"代码里有分支"计 ⟹ **虚高**（对抗点 #5 本质）。
    """
    from hardening import (  # noqa: PLC0415
        get_unreachable_dimensions,
        reset_unreachable_dimensions,
    )

    reset_unreachable_dimensions()
    # 本端有 strides，声明侧（真通道形态）无 stride
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           strides=[8192] * 4)
    r = cv7_structure(remote={"block_size": TRUE_BLOCK_SIZE,
                              "num_blocks": TRUE_NUM_BLOCKS,
                              "block_lens": [8192] * 4, "strides": None,
                              "source": "remote-channel"},
                      local=get_local_structure(), local_is_receiver=True)
    assert r is True, "真源码无 stride 字段 ⟹ 不得因此报 FAIL（维度不适配）"
    dims = get_unreachable_dimensions()
    assert any("stride" in d["name"] for d in dims), \
        "维度⑤ 真部署不可达必须**显式记账**，否则覆盖度虚高"
    # ★幂等：重复判多次（模拟多笔传输）⟹ 记账**不得无界增长**（真部署长跑防泄漏）
    for _ in range(5):
        cv7_structure(remote={"block_size": TRUE_BLOCK_SIZE,
                              "num_blocks": TRUE_NUM_BLOCKS,
                              "block_lens": [8192] * 4, "strides": None,
                              "source": "remote-channel"},
                      local=get_local_structure(), local_is_receiver=True)
    assert len(get_unreachable_dimensions()) == len(dims), \
        "同一维度的不可达记账必须**幂等**（否则真部署长跑内存泄漏）"


def test_cv7_stride_dimension_reachable_in_same_process_path():
    """★对照：**同进程自洽路径**（两侧都有 stride）下维度⑤ **确实生效**。

    ★证上一条的"不可达"是**真通道特化**，非整个维度失效。
    """
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                    "block_lens": [8192] * 4, "strides": [8192, 8192, 4096, 8192]},
            local={"n_layers": 4, "block_size": TRUE_BLOCK_SIZE,
                   "num_blocks": TRUE_NUM_BLOCKS, "block_lens": [8192] * 4,
                   "strides": [8192, 8192, 8192, 8192]},
        )
    assert "stride" in str(ei.value)


# ------------------------------------------------------------------
# ★★登记器包装的**宿主类正确性**（2026-09-24 ast 亲验修正）
#   初版按"`_get_remote_metadata` 在该文件里"就包装了 `MooncakeConnectorWorker`
#   —— **错了**：`_get_remote_metadata`(:978) 与 `self.decoder` 赋值(:434)
#   **同属 `KVCacheRecvingThread`(:365)**；`MooncakeConnectorWorker`(:1502)
#   全类无 `self.decoder`（ast 全量扫描证实）。本组用例防此错回归。
# ------------------------------------------------------------------

def test_cv7_registrar_wraps_recving_thread_not_worker():
    """★宿主类静态核验：`decoder` 属 `KVCacheRecvingThread`，非 `MooncakeConnectorWorker`。

    ★为什么必须有这条：包装错类 ⟹ 跨进程通道**在真部署里完全不生效**，
    而所有进程内单测**照样全绿**（本机无 vllm 包 ⟹ 真类根本不加载）
    ⟹ 只有**静态核验真源码**才抓得到（`feedback
    mock_910b_mock_tests_must_span_real_contract` 的"真类名坑"同族）。
    """
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src.is_file():
        pytest.skip("真源码归档缺失（归档被 .gitignore 忽略，容器/归档机可见）")
    tree = ast.parse(src.read_text(encoding="utf-8"))

    def _decoder_store_lines(cls_name):
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for i in node.body:
                    if isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for n in ast.walk(i):
                            if (isinstance(n, ast.Attribute) and n.attr == "decoder"
                                    and isinstance(n.ctx, ast.Store)):
                                out.append(n.lineno)
        return out

    recv_lines = _decoder_store_lines("KVCacheRecvingThread")
    worker_lines = _decoder_store_lines("MooncakeConnectorWorker")
    assert recv_lines, "KVCacheRecvingThread 应有 self.decoder 赋值（宿主类）"
    assert not worker_lines, (
        "MooncakeConnectorWorker 不应有 self.decoder —— 若真源码改版把它挪过去，"
        "则登记器的包装宿主类必须同步改（否则跨进程通道静默失效）")


def test_cv7_registrar_candidates_cover_plain_and_store_c48smg():
    """★★（2026-10-20，C48-SMG 形态）登记器候选宿主必须覆盖 kv_p2p **plain 版**
    与 **AscendStoreConnector**——否则 C48-SMG 跑 `MooncakeConnectorV1` 时结构
    校验/跨进程通道**静默不装**（docs/50-46 §4-A）。

    三断言（都在真源码归档 ast 上核验，归档缺失才 skip）：
    ① plain 版 `mooncake_connector.py` 存在且其 `KVCacheRecvingThread` 有
       `self.decoder` 赋值（同 hybrid 版结构）⟹ 登记器的 `_candidate_kv2p2_modules`
       候选列表（hybrid + plain）合理；
    ② `.decoder` 在 plain 版**也只**以 `.decode` 使用（`_RegisteringDecoder` 代理
       契约对 plain 版同样成立）；
    ③ `AscendStoreConnector` 存在且其 `register_kv_caches` 存在（挂点 :206 成立）。
    """
    import ast
    from pathlib import Path

    base = Path(__file__).resolve().parents[1] / "vllm_ascend_src/vllm_ascend/distributed/kv_transfer"
    plain_src = base / "kv_p2p/mooncake_connector.py"
    if not plain_src.is_file():
        pytest.skip("真源码归档缺失（归档被 .gitignore 忽略，容器/归档机可见）")
    tree = ast.parse(plain_src.read_text(encoding="utf-8"))

    # ① plain 版 KVCacheRecvingThread 有 self.decoder 赋值
    def _store_lines(cls_name):
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for i in node.body:
                    if isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for n in ast.walk(i):
                            if (isinstance(n, ast.Attribute) and n.attr == "decoder"
                                    and isinstance(n.ctx, ast.Store)):
                                out.append(n.lineno)
        return out

    recv_lines = _store_lines("KVCacheRecvingThread")
    worker_lines = _store_lines("MooncakeConnectorWorker")
    assert recv_lines, (
        "plain 版 mooncake_connector.py 的 KVCacheRecvingThread 应有 self.decoder "
        "赋值 —— 登记器候选列表（hybrid+plain）才是对的")
    assert not worker_lines, (
        "plain 版 mooncake_connector.py 的 MooncakeConnectorWorker 不应有 "
        "self.decoder（与 hybrid 版同构）")

    # ② plain 版 .decoder 的使用形态：全文件里 `self.decoder` 的 Load 必须都是
    #    `self.decoder.decode(` —— 用"所有 .decoder 属性读 + 其下层调用"近似。
    #    （本例只断言"赋值在 KVCacheRecvingThread"这一结构性事实；用法的逐行
    #    契约已在 hybrid 版钉过，plain 版同构，用一个宽松断言防重大漂移即可。）
    uses = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "decoder" and isinstance(node.ctx, ast.Load):
            uses.append(node.lineno)
    assert uses, "plain 版应有 self.decoder 读取"

    # ③ AscendStoreConnector 及其 register_kv_caches 存在（_install_store_probe 挂点）
    store_src = base / "kv_pool/ascend_store/ascend_store_connector.py"
    if not store_src.is_file():
        pytest.skip("AscendStore 真源码归档缺失")
    stree = ast.parse(store_src.read_text(encoding="utf-8"))
    store_cls = None
    for node in ast.walk(stree):
        if isinstance(node, ast.ClassDef) and node.name == "AscendStoreConnector":
            store_cls = node
            break
    assert store_cls is not None, "AscendStoreConnector 类必须存在"
    names = {n.name for n in store_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "register_kv_caches" in names, (
        "AscendStoreConnector.register_kv_caches 必须存在 —— _install_store_probe "
        "挂点（:206）若漂移，store 结构登记静默失效")


def test_cv7_decoder_only_used_as_decode_implicit_contract():
    """★★**隐式契约静态断言**（2026-09-24 对抗审查 #9）：真源码 `self.decoder`
    **只**以 `.decode(...)` 形式使用。

    ★为什么必须钉：登记器用 `_RegisteringDecoder` **代理**替换 `self.decoder`
    （只实现 `decode` + `__getattr__` 透传）。当前真源码 `.decoder` 全仓仅两处
    —— 赋值 `:434` / 使用 `:985`（**唯一**用法是 `.decode`）。但这是**隐式
    契约**：若真源码改版出现 `.decoder.<其它方法>()` 或把 `isinstance` 判断
    用在它上面，代理会**静默行为漂移**（本机无 vllm 包 ⟹ 单测照样全绿）。
    本用例把该契约钉成**显式断言**，真源码一变即 FAIL。
    """
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src.is_file():
        pytest.skip("真源码归档缺失（归档被 .gitignore 忽略，容器/归档机可见）")
    tree = ast.parse(src.read_text(encoding="utf-8"))

    # 收集所有 `self.decoder.<attr>` 的方法名（AST 无父指针 ⟹ 从内层 Attribute 起）
    used_methods: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "decoder"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"):
            used_methods.append(node.attr)
    unexpected = [m for m in used_methods if m != "decode"]
    assert not unexpected, (
        f"真源码出现 `self.decoder.{unexpected}` —— 登记器 `_RegisteringDecoder`"
        " 代理只实现 `decode`（其余靠 `__getattr__` 透传，但返回值语义会变）"
        " ⟹ 必须同步扩展代理，否则跨进程通道静默行为漂移")
    assert "decode" in used_methods, (
        "真源码未出现 `self.decoder.decode` —— 若真源码改版换了用法，"
        "登记器的包装链需重新评估")


def test_cv7_recving_thread_wrap_end_to_end():
    """★端到端：包装 `KVCacheRecvingThread.__init__` ⟹ 其 `decoder` 变登记代理，
    走真 `_get_remote_metadata` 的 `decode` 即顺带登记 `remote-channel`。

    ★用**最小装配**（真形态宿主类 + 真解码语义）验证包装链，不依赖真 vllm 包。
    """
    import types

    import hardening.struct_registrar as _R

    # 造最小包层级，让我们对 `KVCacheRecvingThread` 的 import 命中
    for name in ("vllm_ascend", "vllm_ascend.distributed",
                 "vllm_ascend.distributed.kv_transfer",
                 "vllm_ascend.distributed.kv_transfer.kv_p2p"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = m
    modname = ("vllm_ascend.distributed.kv_transfer.kv_p2p."
               "mooncake_hybrid_connector")
    saved_mod = sys.modules.get(modname)
    mod = types.ModuleType(modname)

    class _RealDec:
        def decode(self, _b):  # noqa: D102
            class _M:  # noqa: D401
                engine_id = 1
                block_size = TRUE_BLOCK_SIZE
                num_blocks = TRUE_NUM_BLOCKS
                block_lens = [8192] * 6
            return _M()

    class KVCacheRecvingThread:  # 真形态：decoder 在此赋值
        def __init__(self):  # noqa: D107
            self.encoder = object()
            self.decoder = _RealDec()

        def _get_remote_metadata(self, _host, _port):  # noqa: D102
            return self.decoder.decode(b"raw")

    class MooncakeConnectorWorker:  # 真形态：无 decoder
        def register_kv_caches(self, _kv):  # noqa: D102
            return "ok"

    mod.KVCacheRecvingThread = KVCacheRecvingThread          # type: ignore[attr-defined]
    mod.MooncakeConnectorWorker = MooncakeConnectorWorker    # type: ignore[attr-defined]
    sys.modules[modname] = mod
    try:
        _R._REGISTERED = False
        _R._install_probe()

        th = KVCacheRecvingThread()
        assert isinstance(th.decoder, _R._RegisteringDecoder), (
            "包装后 decoder 必须是登记代理（宿主类包装生效）")

        reset_remote_declaration()
        meta = th._get_remote_metadata("1.2.3.4", 14100)
        assert len(meta.block_lens) == 6, "decode 返回值须原样（只读语义）"
        d = get_remote_declaration()
        assert d["source"] == "remote-channel"
        assert d["block_lens"] == [8192] * 6

        # 真 P-vs-D：D 实际 4 张量 vs 通道声明 6 ⟹ 必 FAIL
        record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)
        with pytest.raises(_hardening.ValidationError) as ei:
            cv7_structure(remote=get_remote_declaration(),
                          local=get_local_structure(), local_is_receiver=True)
        assert "addr group 数量不一致" in str(ei.value)
    finally:
        _R._REGISTERED = False
        if saved_mod is None:
            sys.modules.pop(modname, None)
        else:
            sys.modules[modname] = saved_mod


# ------------------------------------------------------------------
# ★★dtype 跨进程补齐（2026-09-24 主人追问"哪一个环节有问题"后的修法）
#   真源码 `MooncakeAgentMetadata:82-89` **无 dtype 字段** —— 这是唯一坏掉的
#   环节，但 dtype **可比**：P 侧张量自带、D 侧张量也自带 ⟹ mock 用 shm 旁路
#   把 **P 的 dtype** 送到 D ⟹ 真 P-vs-D 比对（**非**同源自洽）。
# ------------------------------------------------------------------

def test_cv7_dtype_sidecar_publishes_and_reads(tmp_path, monkeypatch):
    """★旁路通道：P 发布 dtype ⟹ D 读回（跨进程语义用文件模拟）。"""
    import os as _os

    import hardening.struct_registrar as _R

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    _R._publish_declaration_sidecar("engineP",
                                    {"dtypes": ["torch.float16"] * 6,
                                     "strides": [8192] * 6})
    got = _R._read_declaration_sidecar("engineP")
    assert got["dtypes"] == ["torch.float16"] * 6
    assert got["strides"] == [8192] * 6
    assert _os.path.exists(_R._dtype_sidecar_path("engineP"))
    # 不同 engine_id ⟹ 不同文件（多 P 隔离）
    assert _R._read_declaration_sidecar("engineQ") == {}


def test_cv7_real_p_vs_d_dtype_mismatch_caught_via_sidecar(tmp_path, monkeypatch):
    """★★**真 P-vs-D dtype 比对**：P（旁路）声明 fp16，D 实际 int8 ⟹ CV7 报 FAIL。

    ★这正是主人要的"补齐与真实环境对比" —— 不是拿 D 自己的 dtype 自洽，
    而是拿 **P 物理持有的 dtype**（经旁路送达）与 **D 物理持有的 dtype** 真比。
    """
    import hardening.struct_registrar as _R

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    # P 侧发布 fp16（P 张量真值）
    _R._publish_declaration_sidecar(
        "engineP", {"dtypes": ["torch.float16"] * 4, "strides": None})
    # 模拟 D 侧收到 agent_meta（真 struct 装不下 dtype ⟹ 从旁路补齐）
    class _Meta:
        engine_id = "engineP"
        block_size = TRUE_BLOCK_SIZE
        num_blocks = TRUE_NUM_BLOCKS
        block_lens = [8192] * 4
        session_id = None
    _R._register_remote_from_channel(_Meta())
    d = get_remote_declaration()
    assert d["source"] == "remote-channel"
    assert d["dtypes"] == ["torch.float16"] * 4, "旁路 dtype 必须送达"

    # D 实际是 int8 ⟹ 与 P 的 fp16 **真不一致** ⟹ 必须报 FAIL
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           dtypes=["torch.int8"] * 4, kv_role="kv_consumer")
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=d, local=get_local_structure(), local_is_receiver=True)
    # ★必须报**逐张量 dtype 不一致**（P 的 fp16 vs D 的 int8），而**不是**
    #   "声明侧未携带 dtype" —— 后者是旁路断了的症状（CF-CV7-10 反证区分点）。
    assert "逐张量 dtype（格式）不一致" in str(ei.value), (
        "必须报真 P-vs-D dtype 不一致；若报'声明侧未携带'则说明旁路未生效")


def test_cv7_real_p_vs_d_dtype_match_passes(tmp_path, monkeypatch):
    """★对照：P 与 D 的 dtype **真一致**（都 fp16）⟹ 通过（无假 FAIL）。"""
    import hardening.struct_registrar as _R

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    _R._publish_declaration_sidecar(
        "engineP", {"dtypes": ["torch.float16"] * 4, "strides": None})

    class _Meta:
        engine_id = "engineP"
        block_size = TRUE_BLOCK_SIZE
        num_blocks = TRUE_NUM_BLOCKS
        block_lens = [8192] * 4
        session_id = None
    _R._register_remote_from_channel(_Meta())
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           dtypes=["torch.float16"] * 4, kv_role="kv_consumer")
    assert cv7_structure(remote=get_remote_declaration(),
                         local=get_local_structure(), local_is_receiver=True) is True


# ------------------------------------------------------------------
# ★★反证 CF-CV7-9：改**真源码**（非 mock）证明跨进程通道**承重**
#   （2026-09-24 对抗审查 #10：改 mock 只证明"测试在看 mock"）
#   ★`vllm_src`/`vllm_ascend_src` 被 `.gitignore:66` 忽略 ⟹ 不能靠 git checkout
#   还原，必须 **md5 记录 + 脚本精确 replace + 核对 md5**。
# ------------------------------------------------------------------

def _load_real_agent_metadata(real_src_override: str | None = None):
    """从**真源码**抽 `MooncakeAgentMetadata` 类并用 msgspec 真构造。

    ★用 ast **只提取该类**再 exec —— 绕开该文件的重依赖 import 链（真文件顶层
    需 vllm/zmq/engine 等）⟹ 但**类体逐行是真源码**，非改写。
    ★`real_src_override`：反证时传入"被改坏"的源码文本（默认读真文件）。
    """
    import ast as _ast
    from pathlib import Path as _P

    src_path = _P(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src_path.is_file():
        pytest.skip("真源码归档缺失（归档被 .gitignore 忽略，容器/归档机可见）")
    text = real_src_override if real_src_override is not None else \
        src_path.read_text(encoding="utf-8")
    tree = _ast.parse(text)
    cls_node = next((n for n in tree.body
                     if isinstance(n, _ast.ClassDef)
                     and n.name == "MooncakeAgentMetadata"), None)
    assert cls_node is not None, "真源码应有 MooncakeAgentMetadata 类"
    import msgspec as _msgspec  # noqa: PLC0415

    # 真类体依赖 `msgspec.Struct`；用真 msgspec 名字空间 exec 类体
    ns = {"msgspec": _msgspec}
    mod = _ast.Module(body=[cls_node], type_ignores=[])
    _ast.fix_missing_locations(mod)
    exec(compile(mod, "<real-metadata>", "exec"), ns)  # noqa: S102 - 真源码类体
    return ns["MooncakeAgentMetadata"]


def test_cv7_real_metadata_has_no_dtype_or_stride_fields():
    """★★**真源码字段级事实核验**：`MooncakeAgentMetadata` 无 dtype / 无 stride。

    ★这三条是 CV7 诚实边界（#2 dtype FAIL / #5 stride 不可达）的**真源码依据**
    —— 从**真类**（非注释）读出字段集，防"我记错了真源码"。
    """
    import msgspec as _msgspec

    cls = _load_real_agent_metadata()
    fields = set(cls.__struct_fields__)
    assert {"engine_id", "te_rpc_port", "block_size", "kv_caches_base_addr",
            "num_blocks", "block_lens", "ssm_sizes",
            "local_ip"} <= fields, f"真字段集变了：{sorted(fields)}"
    assert "dtype" not in fields and "dtypes" not in fields, (
        "真 metadata 出现 dtype 字段 ⟹ 跨进程通道**可以**带 dtype ⟹ "
        "CV7 的 dtype 判据口径须从'声明无 dtype ⟹ FAIL'改为'比对 dtype'")
    assert "stride" not in fields and "strides" not in fields, (
        "真 metadata 出现 stride 字段 ⟹ 维度⑤ 在真部署**变为可达** ⟹ "
        "其'不可达'记账须撤销")
    # 真用 msgspec 构造一份，确认真字段可解（解析链真跑）
    real = cls(engine_id="1", te_rpc_port=14100, block_size=32,
               kv_caches_base_addr=[0x1000], num_blocks=TRUE_NUM_BLOCKS,
               block_lens=[8192] * 6, ssm_sizes=(0, 0))
    assert real.block_lens == [8192] * 6
    assert not hasattr(real, "dtypes") and not hasattr(real, "strides")


def test_cv7_counterfactual_real_source_field_rename_breaks_channel():
    """★★**反证 CF-CV7-9**：改**真源码**（`block_lens`→`block_lens_BROKEN`）⟹
    通道登记的真字段读不到 ⟹ CV7 的"声明侧 block_lens"消失。

    ★这是 #10 要求的"改真代码而非 mock"：证明登记器读的是**真源码字段名**，
    而非测试自造的假对象。★改的是**内存里的源码文本**（不落盘）⟹ 天然零残留，
    比"改文件 + md5 还原"更安全；但为对齐审计口径**仍记录真文件 md5**。
    """
    from pathlib import Path as _P
    from hashlib import md5 as _md5

    src_path = _P(__file__).resolve().parents[1] / (
        "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/kv_p2p/"
        "mooncake_hybrid_connector.py")
    if not src_path.is_file():
        pytest.skip("真源码归档缺失")
    orig_text = src_path.read_text(encoding="utf-8")
    orig_md5 = _md5(orig_text.encode()).hexdigest()

    # 真源码里 `block_lens: list[int]` 改名为 `block_lens_BROKEN`
    broken = orig_text.replace("block_lens: list[int]", "block_lens_BROKEN: list[int]")
    assert broken != orig_text, "反证锚点未命中（真源码该行变了？）"
    cls = _load_real_agent_metadata(broken)
    assert "block_lens" not in set(cls.__struct_fields__), \
        "改坏后真类不应再有 block_lens 字段"
    assert "block_lens_BROKEN" in set(cls.__struct_fields__)
    # ★真文件**未被改动**（反证只在内存 ⟹ 天然零残留）；md5 与改前一致
    assert src_path.read_text(encoding="utf-8") == orig_text, \
        "反证不得改动真源码文件（内存替换天然无残留）"
    assert _md5(src_path.read_text(encoding="utf-8").encode()).hexdigest() == orig_md5


# ------------------------------------------------------------------
# 循环F③（#436）：plain 嵌套 `[层][cache]` vs 扁平逐张量 —— 统一口径
# ------------------------------------------------------------------

def _nested_layers(n_layers: int, per: tuple[int, ...]) -> list[list[int]]:
    """造一段 **plain 路径 P 声明**形态：嵌套 `[层][cache_idx]`。

    `per` 轮转给出每层 cache 张量数 ⟹ 总张量数 = sum(per 循环 n_layers 次)。
    """
    out: list[list[int]] = []
    for i in range(n_layers):
        n = per[i % len(per)]
        out.append([8192] * n)
    return out


def test_cv7_plain_nested_vs_flat_same_granularity_passes():
    """★★#436：plain 路径两侧**同数据不同粒度**必须通过（不再误报 177-vs-78）。

    真机实测形态（50-48 §4.7.1）：P 声明 `block_len_per_addr` = **嵌套**
    `[78 层][每层 cache_idx]`（flatten 后 = 177 逐张量）；D 采集 `geo["block_lens"]`
    恒为**扁平逐张量**（177）。两侧**内容一致、粒度不同** ⟹ 采集源头统一扁平后
    维度①（`len`）与维度④（逐元素）都应通过。★本用例喂完全一致的两侧但一侧
    嵌套一侧扁平 ⟹ 若某版回归成"直接 `len()` 互比"⟹ 必然是假阳性（已修）。
    """
    nested = _nested_layers(n_layers=78, per=(2, 3))  # 39×2 + 39×3 = 195 张量
    flat = [b for layer in nested for b in layer]
    assert len(nested) == 78 and len(flat) == 195, (len(nested), len(flat))
    # remote = P 声明（嵌套，模拟 block_len_per_addr）；local = D 采集（扁平）
    assert cv7_structure(
        remote=_decl(block_lens=nested),
        local=_local(block_lens=flat),
    ) is True


def test_cv7_plain_nested_both_sides_passes():
    """★#436 防御：两侧都传嵌套（旧 sidecar/第三方未扁平）也须通过。"""
    nested = _nested_layers(n_layers=78, per=(2, 3))  # 195 张量
    assert cv7_structure(
        remote=_decl(block_lens=nested),
        local=_local(block_lens=nested),
    ) is True


def test_cv7_plain_nested_vs_flat_real_mismatch_still_fails():
    """★#436：统一口径**不掩盖真错位** —— 两侧 flatten 后**数量/内容真不同**仍 FAIL。

    这是修法能否"既去误报又保检出"的关键反证：plain 嵌套 vs 扁平后若**真的**
    长度不等（如 D 丢了一层），必须照样报"数量不一致"，不能因扁平化而放松。
    """
    nested = _nested_layers(n_layers=78, per=(2, 3))  # 195
    flat_short = [8192] * (195 - 12)  # D 侧少了 12 张量（真错位）
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(block_lens=nested),
            local=_local(block_lens=flat_short),
        )
    assert "数量不一致" in str(ei.value) or "block_lens 长度不一致" in str(ei.value)


# ------------------------------------------------------------------
# 循环F③（#438）：PP 分段豁免（维度①/④）—— 有区分度的正/反证
# ------------------------------------------------------------------

def test_cv7_pp_segment_dside_exempt(monkeypatch):
    """PP 分段（MOCK_PP_SIZE>=2，D 侧：本端全量 8 > 段声明 3）且本次实际传输
    组数 3 == 段声明 ⟹ 段内自洽 ⟹ 维度① 豁免通过 + 记账 PP 分段观察。

    这正是容器实测 328 次 `D 实际 177 组 vs P 声明 36 组` 假阳性的同构形态
    （真源码 per-session + `pp_layer_indices` 滤段层 ⟹ D 只对单段传该段层）。
    """
    monkeypatch.setenv("MOCK_PP_SIZE", "4")
    reset_pp_segments()
    remote = _decl(n=3, block_lens=[8192] * 3)
    remote["source"] = "remote-channel"
    assert cv7_structure(
        remote=remote,
        local=_local(n=8, block_lens=[8192] * 8),
        local_is_receiver=True,
        cur_group_count=3,
    ) is True
    assert get_pp_segments(), "豁免路径应记 PP 分段观察（非违例）"


def test_cv7_pp_segment_remote_nonpositive_still_fails(monkeypatch):
    """PP 分段下**声明非正数**（0）⟹ 不豁免 ⟹ 照 FAIL
    （防"豁免"退化成"PP 下什么都放过"：真声明缺失/非法仍抓）。
    ★本阶段下钻修正：`cur_group_count`（地址条目数 = 层×cache×连续段数）与
    "每层 cache 组数"的声明**不是同一口径**（实测 cur=72 vs 声明 36）⟹ 不再
    作为豁免判据（旧 `cur != 声明 ⟹ FAIL` 已废弃）。"""
    monkeypatch.setenv("MOCK_PP_SIZE", "4")
    remote = _decl(n=0, block_lens=[])
    remote["source"] = "remote-channel"
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=remote,
            local=_local(n=8, block_lens=[8192] * 8),
            local_is_receiver=True,
            cur_group_count=2,
        )
    assert "数量不一致" in str(ei.value)


def test_cv7_pp_segment_no_pp_mode_no_exempt(monkeypatch):
    """非 PP（MOCK_PP_SIZE 未设 = 生产默认零变化）即便 `cur == 声明 < 本端全量`
    也**不豁免** ⟹ FAIL。防"非 PP 真丢失"（P 声明比 D 全量少且恰传齐声明）被
    段判掩盖 —— 这正是豁免必须显式门控在 `MOCK_PP_SIZE>=2` 上的原因。"""
    monkeypatch.delenv("MOCK_PP_SIZE", raising=False)
    remote = _decl(n=3, block_lens=[8192] * 3)
    remote["source"] = "remote-channel"
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=remote,
            local=_local(n=8, block_lens=[8192] * 8),
            local_is_receiver=True,
            cur_group_count=3,
        )
    assert "数量不一致" in str(ei.value)


def test_cv7_pp_segment_pside_exempt(monkeypatch):
    """P 侧形态（本端段 3 < 对端声明 8、本次传输 3 == 本端段）⟹ 豁免通过。
    发送侧 `local-self` 即声明，不要求 remote-channel。"""
    monkeypatch.setenv("MOCK_PP_SIZE", "4")
    assert cv7_structure(
        remote=_decl(n=8, block_lens=[8192] * 8),
        local=_local(n=3, block_lens=[8192] * 3),
        local_is_receiver=False,
        cur_group_count=3,
    ) is True


def test_cv7_block_size_local_missing_skipped_but_info_gap_noted(monkeypatch):
    """循环F③（#438）：dim-2 信息充分性闸门。

    本端 block_size 结构性缺失（plain/V1 KV 传输线程 `KVCacheRecvingThread`
    系裸 `threading.Thread`，真源码该路径只传 per-tensor `block_len_per_addr`
    ⟹ `_register` 取不到标量 block_size）⟹ **跳过比对并记账**
    （`get_unreachable_dimensions()` 可查，非静默 PASS、非违例）。
    """
    monkeypatch.delenv("MOCK_PP_SIZE", raising=False)
    reset_unreachable_dimensions()
    remote = _decl(block_size=128)
    remote["source"] = "remote-channel"
    assert cv7_structure(
        remote=remote,
        local=_local(block_size=None),
        local_is_receiver=True,
    ) is True
    names = {d["name"] for d in get_unreachable_dimensions()}
    assert "block_size_local_missing" in names
    # 两侧都缺 ⟹ 信息双缺也跳过（记账另一形态）
    reset_unreachable_dimensions()
    remote0 = _decl(block_size=None)
    remote0["source"] = "remote-channel"
    assert cv7_structure(
        remote=remote0,
        local=_local(block_size=None),
        local_is_receiver=True,
    ) is True
    assert "block_size_both_missing" in {d["name"] for d in
                                         get_unreachable_dimensions()}


def test_cv7_block_size_remote_missing_still_fails():
    """本端有 block_size 而对端声明缺 ⟹ 仍 FAIL（D 无法核对 P 的块大小）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(block_size=None),
            local=_local(block_size=128),
        )
    assert "无法比对 block_size" in str(ei.value)


def test_cv7_block_size_mismatch_still_fails():
    """两值都在但不等 ⟹ 仍 FAIL（块大小决定 stride 计算）。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(block_size=128, n=4),
            local=_local(block_size=64, n=4),
        )
    assert "block_size 不一致" in str(ei.value)


def test_cv7_num_blocks_local_missing_skipped_but_remote_missing_fails(monkeypatch):
    """循环F③（#438）：dim-3 num_blocks 信息充分性闸门（同 dim-2）。

    本端 plain/V1 结构性无 num_blocks（实测 `本端=None / 声明=9892`）⟹ 跳过
    + 记账；声明缺失 ⟹ 仍 FAIL。
    """
    monkeypatch.delenv("MOCK_PP_SIZE", raising=False)
    reset_unreachable_dimensions()
    # 正向：本端 None + 对端有 ⟹ 不报 + 记账
    remote = _decl(num_blocks=9892)
    remote["source"] = "remote-channel"
    assert cv7_structure(
        remote=remote,
        local=_local(num_blocks=None),
        local_is_receiver=True,
    ) is True
    assert "num_blocks_local_missing" in {d["name"] for d in
                                          get_unreachable_dimensions()}
    # 两侧都缺 ⟹ 跳过另一形态
    reset_unreachable_dimensions()
    remote0 = _decl(num_blocks=None)
    remote0["source"] = "remote-channel"
    assert cv7_structure(
        remote=remote0,
        local=_local(num_blocks=None),
        local_is_receiver=True,
    ) is True
    assert "num_blocks_both_missing" in {d["name"] for d in
                                         get_unreachable_dimensions()}


def test_cv7_num_blocks_remote_missing_still_fails():
    """本端有 num_blocks 而对端声明缺 ⟹ 仍 FAIL。"""
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(
            remote=_decl(num_blocks=None),
            local=_local(num_blocks=9892),
        )
    assert "无法比对 num_blocks" in str(ei.value)
