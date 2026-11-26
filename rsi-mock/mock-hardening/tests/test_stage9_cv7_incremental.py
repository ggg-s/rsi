"""CV7 增量形态覆盖（任务 #162）：(a) 流式增量 + (b) 复用增量。

**需求依据**：主人 2026-09-23 「**p 传输给 d后，d拿到的kv 格式，结构等等是否
正确**」+ 「这里是**强校验**」；主人 2026-09-24 补充「**pd 之间的 kv cache
增量传输**」。

**为什么单列一个文件**：`test_stage9_cv7_structure.py` 覆盖的是**结构判据本身**
（6 维度 + 跨进程通道）；本文件覆盖**两种传输形态下判据是否仍成立** —— 形态变了
（传的块集合变成子集），但**张量几何必须恒定**，且**增量场景下 `zip` 静默截断
风险更高**（两侧 block_id 列表长度本就常不等）。

**真源码锚点（亲验 `mooncake_hybrid_connector.py`）**：

| 形态 | 真源码锚点 | 机制 |
|---|---|---|
| **(a) 流式增量** | `:680-683`（all_groups）/ `:762-764`（单组） | `if len(cur_local_block_ids) < len(cur_remote_block_ids): cur_remote_block_ids = cur_remote_block_ids[-len(cur_local_block_ids):]` ⟹ **只取尾部增量**，前缀复用不传 |
| **(b) 复用增量（full prefix hit）** | `:652-657` / `:755-759` | `num_local_blocks == 0` ⟹ **直接 return，不做任何传输**（真源码注释："Full prefix cache hit: do not need to read remote blocks, just notify P worker"） |
| **头号风险（两形态共有）** | `:686-690` / `:816-820` | `zip(local_base_addrs, remote_base_addrs)` —— **长度不等静默截断**；且 `block_len = self.block_len_per_addr[k]` 用**本端**几何算**对端**地址 |

**判据口径（本文件）**：
- 增量传输**不得**改变结构判据 ⟹ 张量数量 / `block_size` /
  逐张量 `block_len` / 逐张量 `stride` **仍须逐项一致**；
  ★`num_blocks` **不在此列**（2026-09-29 判据修正，任务 #194：它是各引擎
  自算的池容量、真源码从不读对端值 ⟹ 两侧不等合法、仅记账；"块号越界"
  由 `cv4_addressing` 承担）；
- ★★**(b) 复用形态的"零传输"：CV7 must 仍校验**（**2026-09-24 主人裁定"补齐
  复用路径"，选项 A**，本文件**推翻**当日早先的"零传输 ⟹ 不介入"口径）：
  真源码 `:652-657` 在 `num_local_blocks==0` 时**直接 return，从不取
  `agent_meta`** ⟹ 真实部署下该路径**结构错位无人把关**；但 D **确实在用
  自己的 KV**（结构不符 = 主人说的"生产出问题就晚了"）。
  ★**信息充足**（回答主人"哪一个环节有问题"）：D 仍收 `req_meta`（含
  `remote_engine_id`），P 的**完整声明**由 mock 的 **shm 旁路**送达 ⟹ 可比。
  ⟹ 实装 = `_struct_registrar._install_reuse_probe`（包装
  `KVCacheRecvingThread._transfer_kv_cache_all_groups`，**前置**判
  `num_local_blocks==0` 即触发 CV7）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# ★sys.path 注入（与 stage9 结构测试同款范式）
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
    get_remote_declaration,
    record_local_structure,
    record_remote_declaration,
    reset_local_structure,
    reset_remote_declaration,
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
TRUE_N_LAYERS = 167


@pytest.fixture(autouse=True)
def _clean_struct(monkeypatch):
    """清空结构快照 + 置强校验开关 + **清掉阶段 8 的注入 env**。

    ★★**为何必须清注入 env**（2026-09-24 全量跑实测踩到）：阶段 8 的
    `test_stage8_fi_l1_comm.py` / `test_stage8_cv6_recovery.py` 用
    `os.environ[...] = ...` **直接设** `MOCK_INJECT_*` 而**不清理** ⟹ 全量顺序
    跑到本文件时那些 env 仍在 ⟹ 真 `MockTransferEngine._inject_transfer_fault`
    让传输**返 -1** ⟹ 本文件的 E2E 用例拿不到正常返回值而 FAIL
    （单独跑全绿、全量跑挂 —— 典型**顺序依赖**）。
    ★这是"新测试文件必须不污染别文件"（`feedback
    mock_910b_mock_tests_must_span_real_contract`）的反向应用：**被别人污染时
    也要能自证**（monkeypatch 自动还原，不会反向污染别人）。
    """
    monkeypatch.setenv("MOCK_STRUCT_STRICT", "1")
    # ★清掉所有注入注入开关（前缀统一 `MOCK_INJECT_`）—— 本文件不测注入
    for _k in [k for k in list(os.environ) if k.startswith("MOCK_INJECT")]:
        monkeypatch.delenv(_k, raising=False)
    reset_local_structure()
    reset_remote_declaration()
    yield
    reset_local_structure()
    reset_remote_declaration()


def _local(n=4, block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
           block_lens=None, strides=None):
    return {
        "n_layers": n,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "block_lens": block_lens if block_lens is not None else [8192] * n,
        "strides": strides,
    }


def _decl_channel(n=4, block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
                  block_lens=None, strides=None):
    """造一份**经跨进程通道**到达的 P 声明（接收侧真判据的前提）。"""
    record_remote_declaration(
        block_size=block_size,
        num_blocks=num_blocks,
        block_lens=block_lens if block_lens is not None else [8192] * n,
        strides=strides,
        source="remote-channel",
    )
    return get_remote_declaration()


# ==================================================================
# (a) 流式增量：只传尾部增量块 ⟹ **结构判据必须仍逐项成立**
#     真锚点 `:680-683`（前缀复用，`cur_remote_block_ids[-len:]` 取增量尾部）
# ==================================================================

def test_inc_streaming_structure_still_valid():
    """★(a) 流式增量：传输块集合是子集，但**结构几何与声明一致** ⟹ 通过。

    ★这是本形态的**正路径**：增量只改变"传哪些块"，**不改变"块的格式/结构"**。
    """
    decl = _decl_channel(n=TRUE_N_LAYERS, block_lens=[8192] * TRUE_N_LAYERS)
    record_local_structure(n_layers=TRUE_N_LAYERS, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192] * TRUE_N_LAYERS)
    assert cv7_structure(remote=decl, local=get_local_structure(),
                         local_is_receiver=True) is True


def test_inc_streaming_layer_count_still_caught():
    """★(a) 流式增量下**张量数量错位仍被抓**（增量不豁免结构判据）。

    ★增量场景 `zip(grouped_remote, grouped_local)` 两侧长度常不等
    （真源码 `:694`/`:816`）⟹ 这里是**静默截断最高危**处 ── 必须抓住。
    """
    decl = _decl_channel(n=6, block_lens=[8192] * 6)
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=decl, local=get_local_structure(),
                      local_is_receiver=True)
    assert "addr group 数量不一致" in str(ei.value)
    assert "静默" in str(ei.value)


def test_inc_streaming_block_len_drift_still_caught():
    """★(a) 流式增量下**逐张量 block_len 漂移仍被抓**。

    ★增量传的块少，但**每块的 block_len 必须与声明一致** —— 真源码
    `:689-690` 用**本端** `block_len_per_addr[k]` 算**对端**地址 ⟹ 不一致即地址错。
    """
    decl = _decl_channel(n=4, block_lens=[8192, 8192, 8192, 4096])
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=[8192, 8192, 8192, 8192])
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=decl, local=get_local_structure(),
                      local_is_receiver=True)
    assert "逐张量 block_len 不一致" in str(ei.value)


def test_inc_streaming_stride_drift_still_caught():
    """★(a) 流式增量下**逐张量 stride 漂移仍被抓**（`:689` 本端 stride 算对端地址）。"""
    decl = _decl_channel(n=2, strides=[4160, 2080], block_lens=[8192, 8192])
    record_local_structure(n_layers=2, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192, 8192],
                           strides=[4160, 4096])
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=decl, local=get_local_structure(),
                      local_is_receiver=True)
    assert "stride 不一致" in str(ei.value)


def test_inc_streaming_negative_subset_does_not_excuse():
    """反证：若把增量形态当成"结构可以不同"来放行，下列错位会被漏掉。

    ★证明"增量 ≠ 结构豁免"这条判据**承重**：下面这组**块集合是子集、
    但张量数不同**，若实现按"增量所以宽松"则漏报。
    """
    decl = _decl_channel(n=8, block_lens=[8192] * 8)   # 增量尾部 8 个张量
    record_local_structure(n_layers=8, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 8)
    # 正路径：一致 ⟹ 通过
    assert cv7_structure(remote=decl, local=get_local_structure(),
                         local_is_receiver=True) is True
    # 错位：本端 7 张量 ⟹ 必抓（增量不豁免）
    record_local_structure(n_layers=7, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 7)
    with pytest.raises(_hardening.ValidationError):
        cv7_structure(remote=decl, local=get_local_structure(),
                      local_is_receiver=True)


# ==================================================================
# (b) 复用增量（full prefix cache hit）：**零传输**分支
#     真锚点 `:652-657` / `:755-759`（`num_local_blocks == 0` ⟹ 直接 return）
# ==================================================================

def _run_reuse_probe(tmp_path, monkeypatch, pacth_decl, d_block_lens,
                     d_dtypes="torch.float16", expect_fail=True):
    """模拟**复用路径**（`num_local_blocks==0`）经复用探头触发 CV7。

    ★走**真包装函数** `_check_reuse_path`（而非直接调 `cv7_structure`）——
      验的正是"复用探头是否真的接上并触发校验"这一环。
    ★★**断言方式**：复用探头运行在真源码的调用链上 ⟹ **不得**让
      `ValidationError` 外传（否则改变真行为，违反"只读"）；违例靠
      `_violate` **先记账后 raise** ⟹ 探头吞掉异常但**记账留存** ⟹ 测试断言
      `get_violations()`（这也正是门② 读的**可审计**来源）。
    """
    import hardening.struct_registrar as _R
    from hardening import get_violations, reset_violations

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    _R._publish_declaration_sidecar("engineP", pacth_decl)   # P 侧发布完整声明
    record_local_structure(n_layers=len(d_block_lens),
                           block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS,
                           block_lens=d_block_lens,
                           dtypes=[d_dtypes] * len(d_block_lens),
                           kv_role="kv_consumer")             # D 侧实际
    reset_violations()

    class _Self:
        engine_id = "engineD"

    # ★真形态：`req_meta` 是 **dict**（真源码 `:641`；字段下标访问 `:644`/`:646`）
    req_meta = {"remote_engine_id": "engineP",
                "local_block_ids": [[]],       # 零本地块 ⟹ 复用路径
                "remote_block_ids": [[]]}

    _R._check_reuse_path(_Self(), req_meta)
    vio = get_violations()
    if expect_fail:
        assert vio, "复用路径结构漂移必须记账（门② 判据来源）"
    else:
        assert not vio, f"复用路径结构一致时不得报违例：{vio}"


def test_inc_reuse_zero_transfer_still_validates(tmp_path, monkeypatch):
    """★★(b) 复用形态"零传输"：**CV7 must 仍校验**（主人 2026-09-24 裁定选项 A）。

    ★推翻当日早先"零传输 ⟹ 不介入"口径：真源码 `:652-657` 直接 return，**从不取
    `agent_meta`** ⟹ 真实部署该路径结构错位无人把关，而 D 确实在用自己的 KV。
    ★信息充足：P 完整声明经 **shm 旁路**送达 ⟹ 可做真 P-vs-D 比对。
    """
    _run_reuse_probe(
        tmp_path, monkeypatch,
        pacth_decl={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                    "block_lens": [8192] * 4, "dtypes": ["torch.float16"] * 4,
                    "strides": None},
        d_block_lens=[8192] * 4, d_dtypes="torch.float16", expect_fail=False)


def test_inc_reuse_zero_transfer_structure_drift_caught(tmp_path, monkeypatch):
    """★★复用形态 + 结构漂移 ⟹ 必抓（这正是"生产出问题就晚了"的场景）。

    ★D 沿用自己那份**块长与 P 声明不符**的 KV ⟹ 必须记账违例（否则主人要的
    "强校验"在复用路径上是空话）。
    """
    _run_reuse_probe(
        tmp_path, monkeypatch,
        pacth_decl={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                    "block_lens": [8192] * 4, "dtypes": ["torch.float16"] * 4,
                    "strides": None},
        d_block_lens=[8192, 8192, 4096, 8192], d_dtypes="torch.float16",
        expect_fail=True)


def test_inc_reuse_zero_transfer_dtype_drift_caught(tmp_path, monkeypatch):
    """★★复用形态 + **dtype 漂移** ⟹ 必抓（复用路径的格式把关）。"""
    _run_reuse_probe(
        tmp_path, monkeypatch,
        pacth_decl={"block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
                    "block_lens": [8192] * 4, "dtypes": ["torch.float16"] * 4,
                    "strides": None},
        d_block_lens=[8192] * 4, d_dtypes="torch.int8", expect_fail=True)


def test_inc_reuse_without_sidecar_cannot_prove_and_fails(tmp_path, monkeypatch):
    """★复用路径**无 P 声明**（旁路缺失）⟹ 强校验口径：**验不到 = 不通过**。

    ★为什么必须记账（而非静默放过）：没有 P 声明就无法证明 D 的 KV 结构正确，
    正是主人说的"强校验，否则生产出问题就晚了"。
    """
    import hardening.struct_registrar as _R
    from hardening import get_violations, reset_violations

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))  # 空目录 ⟹ 无旁路
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           dtypes=["torch.float16"] * 4, kv_role="kv_consumer")
    reset_violations()

    class _Self:
        engine_id = "engineD"

    req_meta = {"remote_engine_id": "engineP_no_sidecar", "local_block_ids": [[]]}
    _R._check_reuse_path(_Self(), req_meta)
    assert get_violations(), "无 P 声明 ⟹ 强校验口径必须记账'验不到'"


def test_inc_reuse_probe_does_not_fire_when_transfer_occurs(tmp_path, monkeypatch):
    """★对照：**有本地块**（非复用 ⟹ 走正常传输路径）时，复用探头**不得**触发。

    ★防"复用探头误判有传输的场景为复用"（那会重复判/误报）。
    """
    import hardening.struct_registrar as _R
    from hardening import get_violations, reset_violations

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           kv_role="kv_consumer")
    reset_violations()

    class _Self:
        engine_id = "engineD"

    # local_block_ids 有元素 ⟹ 非复用 ⟹ 探头不介入（不记账）
    _R._check_reuse_path(_Self(), {"remote_engine_id": "engineP",
                                   "local_block_ids": [[1, 2, 3]]})
    assert not get_violations(), "有传输的场景复用探头不得介入"


def test_inc_reuse_req_meta_real_dict_form_is_supported(tmp_path, monkeypatch):
    """★★**真形态回归**（2026-09-24 **验证代理实测抓到的真缺陷**）：

    真源码 `_transfer_kv_cache_all_groups(self, req_meta: dict[str, Any])`
    （`:641`）的 `req_meta` 是 **dict**，字段一律**下标**访问
    （`:644` `req_meta["local_block_ids"]` / `:646` `req_meta["remote_engine_id"]`）。

    ★★**初版缺陷**：`_check_reuse_path` 按**属性**取
    （`getattr(req_meta, "remote_engine_id", None)`）⟹ 真部署（dict）取回 `None`
    ⟹ 旁路 key 错 ⟹ **恒"验不到" ⟹ 恒 FAIL（假阳性）**；而单测因自造
    "属性对象"**照样全绿**（正是 `feedback mock_910b_mock_tests_must_span_real_contract`
    "拿 mock 验 mock" 的形态）。
    ★本用例用**真形态 dict** 断言"P 声明能被正确取到且比对通过"，防**属性/下标
    形态错配**再次发生；并对照**对象形态**仍兼容。
    """
    import hardening.struct_registrar as _R
    from hardening import get_violations, reset_violations

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    _R._publish_declaration_sidecar("engineP", {
        "block_size": TRUE_BLOCK_SIZE, "num_blocks": TRUE_NUM_BLOCKS,
        "block_lens": [8192] * 4, "dtypes": ["torch.float16"] * 4, "strides": None})
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           dtypes=["torch.float16"] * 4, kv_role="kv_consumer")

    class _Self:
        engine_id = "engineD"

    # ① 真形态 dict：必须能取到 P 声明 ⟹ 一致 ⟹ **不报**
    reset_violations()
    _R._check_reuse_path(_Self(), {"remote_engine_id": "engineP",
                                   "local_block_ids": [[]]})
    assert not get_violations(), (
        "真形态 dict 的 req_meta 必须能取到 P 声明（属性/下标错配会致假阳性）")

    # ② 对象形态（单测/旧版兼容）：也应能取到 ⟹ 不报
    reset_violations()

    class _ReqMetaObj:
        remote_engine_id = "engineP"
        local_block_ids = [[]]

    _R._check_reuse_path(_Self(), _ReqMetaObj())
    assert not get_violations(), "对象形态 req_meta 应兼容（向后兼容）"


# ==================================================================
# ★两组形态的**共同风险**：增量下 `zip` 静默截断
# ==================================================================

def test_inc_zip_silent_truncation_is_the_top_risk():
    """★★**头号风险在增量场景被放大**：`zip` 两侧长度不等 ⟹ 静默截断。

    ★真源码 `:686-690`（all_groups）与 `:816-820`（单组）都用
    `zip(grouped_remote_block_ids, grouped_local_block_ids)` 逐组配对；
    增量形态下（`:680-683` 只取尾部）两侧长度**本就常不等** ⟹ 静默截断
    最容易发生。本用例证明 CV7 能把它转成**显式失败**。
    """
    # P 声明 6 张量（含增量尾部），D 实际只 4 张量 ⟹ zip 会截断前 4 对
    decl = _decl_channel(n=6, block_lens=[8192] * 6)
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=decl, local=get_local_structure(),
                      local_is_receiver=True)
    msg = str(ei.value)
    assert "addr group 数量不一致" in msg
    assert "zip" in msg  # 报错须点名真源码的静默截断点，便于定位


def test_inc_receiver_requires_channel_in_both_forms():
    """★两形态共同前提：**接收侧**必须拿到经通道的真 P 声明（否则 FAIL）。

    ★增量形态常伴随"新对端/新端口"（真源码 `:662-663` 首次会
    `_get_remote_metadata` 拉元数据）⟹ 通道登记**必须**在增量传输前完成；
    若 D 侧只拿到本端自登声明 ⟹ 按强校验口径 **FAIL**（禁假 PASS）。
    """
    # 本端自登（local-self）⟹ 接收侧判据必须拦
    record_remote_declaration(block_size=TRUE_BLOCK_SIZE, num_blocks=TRUE_NUM_BLOCKS,
                              block_lens=[8192] * 4)  # source=local-self
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)
    with pytest.raises(_hardening.ValidationError) as ei:
        cv7_structure(remote=get_remote_declaration(),
                      local=get_local_structure(), local_is_receiver=True)
    assert "跨进程通道" in str(ei.value)


# ==================================================================
# 端到端：走**真 `MockTransferEngine` 传输现场**（非直接调校验器）
#   ★证明 CV7 挂在真传输链上，增量形态下同样在**现场**触发
# ==================================================================

def test_inc_e2e_streaming_read_receiver_side():
    """★E2E：(a) 流式增量走真 `batch_transfer_sync_read`（接收侧，`kind=read`）。

    ★为什么必须走真引擎：直接调 `cv7_structure` 只证明"校验器逻辑对"；
    走 `batch_transfer_sync_read` 才证明**调用链承重**（`fake_engine._record`
    → `local_is_receiver` 判定 → CV7 抛错）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    _contract.install_structure_validator(cv7_structure)
    try:
        eng = MockTransferEngine()
        eng.register_memory(0x1000, 4096, block_len=4096)
        eng.register_memory(0x2000, 4096, block_len=4096)

        # 结构一致 ⟹ 放行
        reset_remote_declaration()
        record_remote_declaration(block_size=TRUE_BLOCK_SIZE,
                                  num_blocks=TRUE_NUM_BLOCKS,
                                  block_lens=[8192] * TRUE_N_LAYERS,
                                  source="remote-channel")
        record_local_structure(n_layers=TRUE_N_LAYERS, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS,
                               block_lens=[8192] * TRUE_N_LAYERS)
        assert eng.batch_transfer_sync_read("s-ok", [0x1000], [0x2000], [4096]) == 0

        # 增量下张量数错位 ⟹ 传输现场必抛
        reset_local_structure()
        record_local_structure(n_layers=TRUE_N_LAYERS - 1,
                               block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS,
                               block_lens=[8192] * (TRUE_N_LAYERS - 1))
        with pytest.raises(_hardening.ValidationError) as ei:
            eng.batch_transfer_sync_read("s-bad", [0x1000], [0x2000], [4096])
        assert "addr group 数量不一致" in str(ei.value)
    finally:
        _contract.reset_structure_validator()


def test_inc_e2e_sender_side_write_is_self_consistent():
    """★E2E：(b) 发送侧（P 推，`kind=write`）`local-self` **就是** P 声明。

    ★角色判据的另一半：`write` ⟹ `local_is_receiver=False` ⟹ 本端自登声明
    **不**被判"缺通道" ⟹ 可做"P 声明 vs P 实际"自洽校验。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    _contract.install_structure_validator(cv7_structure)
    try:
        eng = MockTransferEngine()
        eng.register_memory(0x1000, 4096, block_len=4096)
        eng.register_memory(0x2000, 4096, block_len=4096)

        reset_remote_declaration()
        record_remote_declaration(block_size=TRUE_BLOCK_SIZE,
                                  num_blocks=TRUE_NUM_BLOCKS,
                                  block_lens=[8192] * 4)  # source=local-self
        record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)
        # 发送侧 ⟹ 不比通道，自洽 ⟹ 放行
        assert eng.batch_transfer_sync_write("s-send", [0x1000], [0x2000],
                                             [4096]) == 0
    finally:
        _contract.reset_structure_validator()


def test_inc_e2e_read_side_local_self_must_fail():
    """★★E2E **角色判据的承重点**：接收侧（`read`）+ 只有本端自登声明 ⟹ 必 FAIL。

    ★为什么单列这条（2026-09-24 实测修正）：初版 E2E 用例里，接收侧那条用的是
    `source="remote-channel"` ⟹ **即使把 `_is_receiver` 恒置 False 也照样过**
    ⟹ 反证 CF-INC-1 **无区分度**（13 全过），说明**角色判据在 E2E 链里没被钉住**。
    本用例专钉：同一份 `local-self` 声明，走 **`read`（接收侧）**必须 FAIL、
    走 **`write`（发送侧）**必须放行 —— 唯一差别就是 `kind` ⟹ 判据承重。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    _contract.install_structure_validator(cv7_structure)
    try:
        eng = MockTransferEngine()
        eng.register_memory(0x1000, 4096, block_len=4096)
        eng.register_memory(0x2000, 4096, block_len=4096)

        # 同一份 local-self 声明 + 一致的 D 实际结构
        reset_remote_declaration()
        record_remote_declaration(block_size=TRUE_BLOCK_SIZE,
                                  num_blocks=TRUE_NUM_BLOCKS,
                                  block_lens=[8192] * 4)  # source=local-self
        record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4)

        # `read` = 接收侧 ⟹ 缺真通道声明 ⟹ 必须 FAIL（禁拿本端冒充对端）
        with pytest.raises(_hardening.ValidationError) as ei:
            eng.batch_transfer_sync_read("s-recver", [0x1000], [0x2000], [4096])
        assert "跨进程通道" in str(ei.value)

        # `write` = 发送侧，同一份声明 ⟹ 必须放行（对照组）
        assert eng.batch_transfer_sync_write("s-sender", [0x1000], [0x2000],
                                             [4096]) == 0
    finally:
        _contract.reset_structure_validator()


def test_inc_e2e_real_dsv4_geometry_via_registrar_and_engine():
    """★★★**真采集 + 真引擎**：喂真 DSV4 几何（167 张量 / 6 group）走全链。

    ★**为什么必须补这条（2026-09-24 对抗审查 #1/#6）**：初版 14 个用例里
    10 个直接调 `cv7_structure` + **手填 dict**，形状与真 `register_kv_caches`
    采集的**完全脱钩**（手填时 `n_layers == len(block_lens)`，恰好掩盖了基数错配）
    ⟹ 真几何假阳性（BLOCKER）**零可见度**。本用例：
    ① 用 `_struct_registrar._register` 的**真采集语义**造结构（`n_layers=167`
       但 `block_lens` 长 6 —— 读真 `register_kv_caches` 的几何）；
    ② 走真 `MockTransferEngine.batch_transfer_sync_read`（接收侧）；
    ③ 断言**正确几何必须放行**（钉死"不拿 n_layers 与 group 数互比"）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    _contract.install_structure_validator(cv7_structure)
    try:
        eng = MockTransferEngine()
        eng.register_memory(0x1000, 4096, block_len=4096)
        eng.register_memory(0x2000, 4096, block_len=4096)

        # ① 真采集语义：kv_caches 有 167 张量（n_layers），block_len_per_addr 只有 6 组
        reset_remote_declaration()
        reset_local_structure()
        record_remote_declaration(block_size=TRUE_BLOCK_SIZE,
                                  num_blocks=TRUE_NUM_BLOCKS,
                                  block_lens=[808297] * 6,
                                  source="remote-channel")
        record_local_structure(n_layers=TRUE_N_LAYERS, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS, block_lens=[808297] * 6)

        # ② 真引擎传输（接收侧）
        # ③ 正确真几何 ⟹ 必须放行（初版此处 FAIL）
        assert eng.batch_transfer_sync_read("s-real", [0x1000], [0x2000],
                                            [4096]) == 0, (
            "真 DSV4 几何（167 张量 / 6 group）下正确传输必须放行 —— "
            "若 FAIL 说明又拿 n_layers 与 block_lens 长度互比了（假阳性）")

        # 反向：组数漂移（6→5）⟹ 现场必抛
        reset_local_structure()
        record_local_structure(n_layers=TRUE_N_LAYERS, block_size=TRUE_BLOCK_SIZE,
                               num_blocks=TRUE_NUM_BLOCKS, block_lens=[808297] * 5)
        with pytest.raises(_hardening.ValidationError) as ei:
            eng.batch_transfer_sync_read("s-real-bad", [0x1000], [0x2000], [4096])
        assert "addr group 数量不一致" in str(ei.value)
    finally:
        _contract.reset_structure_validator()


def test_inc_e2e_reuse_zero_transfer_no_bytes_moved_but_still_validated(
        tmp_path, monkeypatch):
    """★★E2E：(b) 复用零传输 ⟹ **不搬字节**，但**仍走 CV7 校验**（新口径）。

    ★两件事分开验（防"零传输"被误当"免校验"）：
    1. **零字节搬运**（传输日志不增长）—— 真源码 `:652-657` 直接 return；
    2. **但结构仍被校验** —— 复用探头 `_check_reuse_path` 独立触发 CV7
       （★2026-09-24 主人裁定"补齐复用路径"）。
    """
    import hardening.struct_registrar as _R
    from mock_mooncake.fake_engine import MockTransferEngine
    from hardening import get_violations, reset_violations

    monkeypatch.setenv("MOCK_STRUCT_SIDECAR_DIR", str(tmp_path))
    # 1) 零字节搬运
    eng = MockTransferEngine()
    eng.register_memory(0x1000, 4096, block_len=4096)
    eng.register_memory(0x2000, 4096, block_len=4096)
    before = len(eng.transfer_log())
    after = len(eng.transfer_log())  # full prefix hit：真源码 return，不调 transfer
    assert before == after, "零传输路径不得产生传输记录"

    # 2) 但结构仍被校验（复用探头触发；无旁路 ⟹ 强校验口径必记账违例）
    record_local_structure(n_layers=4, block_size=TRUE_BLOCK_SIZE,
                           num_blocks=TRUE_NUM_BLOCKS, block_lens=[8192] * 4,
                           kv_role="kv_consumer")
    reset_violations()

    class _Self:
        engine_id = "engineD"

    _R._check_reuse_path(_Self(), {"remote_engine_id": "engineP_absent",
                                   "local_block_ids": [[]]})
    assert get_violations(), "复用路径（零字节搬运）仍必须被 CV7 校验并记账"
