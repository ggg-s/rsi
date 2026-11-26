"""层 L1 回归门：地址取址层「越界显式化」（S4/S1-lite/S2-结构）。

**本测试针对的痛点**（`docs/50-32` §3.7 + `docs/1x_adversarial_reviews/1x_31`）：
mock 的 CPU-等价 slot-mapping kernel `blk = bt[row_off + blk_idx]` 越界**只在
"跨整表"时才抛**，**列越界静默**（实测 reqs=8/stride=2 时 7/8 静默读邻请求块）。
若不显式判，UP-001 类越界在放大几何下**静默通过**（比不检更坏）。

**本层判据 = 列边界 `0 <= blk_idx < stride`**（★**不是** `row_off+blk_idx < len(bt)`
—— 后者是 1x_31 拦下的 BLOCKER：摊平长度只在跨整表时报，列越界仍静默）。

**对照真契约**（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）：
1. **真 v0.30 kernel**（`vllm_ascend/ops/triton/compute_slot_mapping.py:216-219`。
   ★该文件是 **v0.30 新增**，本仓基线当前为 **v0.23**（`vllm_ascend_src/` 无此文件）
   ⟹ 行号引自 v0.30 快照 `/tmp/v030_static/`；真部署 DSV4 走此 kernel 已核：
   `model_runner_v1.py:1621` 调单数 `compute_slot_mapping` → `MultiGroupBlockTable`
   （`npu_input_batch.py:132`）；`worker/v2/block_table.py` 的复数版是
   `VLLM_USE_V2_MODEL_RUNNER` 门控的死路径）用
   `mask = block_table_window_offsets < block_table_stride, other=0`
   ⟹ 界是 **stride**、越界**返 0**（非 raise）⟹ mock 侧须 faithful：
   v0.30 越界**只观测不 raise、计算值仍 0**。
2. **真 v0.23 kernel**（`vllm/v1/worker/block_table.py` 上游）无 mask ⟹ 真机
   静默读脏；mock 侧越界**只观测不 raise**（改语义会与真机不符）。
3. **两版 kernel 签名**：v0.23 收 `block_table_stride`（位置参数）；v0.30 收
   `block_table_strides_ptr`（flat 地址数组）⟹ 判据**分体**取 stride 来源。

**下游判据接线（B-3）**：L1 **只观测落盘**，判据在
`scripts/e2e_acceptance.sh` 的 **L8 门**（读 `MOCK_OOB_L1_LEDGER` 三态：
有 `oob_l1` ⟹ FAIL / 有 `oob_l1_armed` 心跳 ⟹ PASS / 皆无 ⟹ NA）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_oob_strict_l1.py -v
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


def _load_tck(monkeypatch, *, strict: bool):
    """加载/重载 triton_cpu_kernels，按需设开关（★重载以刷新模块级计数）。"""
    if strict:
        monkeypatch.setenv("MOCK_OOB_STRICT", "1")
    else:
        monkeypatch.delenv("MOCK_OOB_STRICT", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L1A", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L1B", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L1C", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_VERBOSE", raising=False)
    import mock_torch_npu.triton_cpu_kernels as tck

    importlib.reload(tck)
    return tck


@pytest.fixture(autouse=True)
def _restore_tck_module_after_file():
    """★B-6（对抗复核）：`_load_tck` 用 `importlib.reload` **替换模块对象**。

    其它测试文件若在 reload 前 `import tck` 持有**旧模块引用**，会拿到陈旧对象
    （`_CPU_KERNELS` 注册散失）⟹ 跨文件顺序依赖（同阶段 6 教训）。本 fixture 在
    **每个用例后**把模块重载回默认态 + 清计数，保证本文件不污染后续文件。
    """
    yield
    try:
        import mock_torch_npu.triton_cpu_kernels as tck  # noqa: PLC0415

        importlib.reload(tck)
        tck.reset_oob_l1_count()
    except Exception:  # noqa: BLE001 - 尽力而为
        pass


def _run_v023(tck, *, reqs: int, stride: int, positions: list[int]) -> None:
    """跑 v0.23 CPU kernel（`_compute_slot_mapping_cpu`）。"""
    import torch

    n = len(positions)
    bt = torch.arange(reqs * stride, dtype=torch.int64).reshape(reqs, stride)
    qsl = torch.arange(0, n + 1, dtype=torch.int64)
    pos = torch.tensor(positions, dtype=torch.int64)
    sm = torch.zeros(max(n, 1), dtype=torch.int64)
    tck._compute_slot_mapping_cpu(
        n, n, qsl, pos, bt, stride, 32, sm, grid=(n + 1,),
        TOTAL_CP_WORLD_SIZE=1, BLOCK_SIZE=1024, COMPRESS_RATIO=1, PAD_ID=-1,
    )


def _run_v030(tck, *, reqs: int, stride: int, bs: int, positions: list[int],
              circ: bool = False):
    """跑 v0.30 fused CPU kernel（`_fused_groups_cpu_impl`，单组）。

    ★A1（对抗 B 修复）：原传 `1, 1` 作 `(num_tokens, max_num_tokens)` ⟹ mock 内
    `if i >= max_tok: break` 使**只有 token 0 被处理**（`positions` 的其余元素被
    跳过）⟹ 名为"多 token"的用例其实只测 1 个。现传 **真实 token 数 `n`**，使
    `positions` 全部被处理。

    ★`qsl` 形态按 `reqs` 分派（两种合法用法，均**处理全部 token**）：
      - `reqs == 1` ⟹ **单请求含 n token**：`qsl=[0, n]`（mock 只读 1 个请求行，
        该行内 n 个 token 逐一处理）。
      - `reqs >= n` ⟹ **reqs 请求、前 n 个各 1 token**：`qsl=arange(0, n+1)`
        （mock 对前 n 个请求各处理其 1 个 token，`row_off=req*stride` 落在 `bt`
        的 reqs 行内 ⟹ 不越界；`reqs > n` 的尾部请求不在 qsl 内、不被处理）。
      其它（`1 < reqs < n`）⟹ 断言失败（避免"请求数/行数/token 数"三者错配
      致静默假覆盖：`qsl=arange(0,n+1)` 会读到 `bt` 不存在的行）。
    ★另：返回 `sm`（int32 numpy）供调用方断言**计算值**（faithful 语义）。
    """
    import torch

    tck._install_addr_registry()  # 建 addr→tensor 注册表（真部署由 install() 装）
    bt = torch.arange(reqs * stride, dtype=torch.int32).reshape(reqs, stride)
    n = len(positions)
    assert reqs == 1 or reqs >= n, (
        f"reqs={reqs} 与 token 数 n={n} 不匹配：只支持 reqs==1（单请求 n token）"
        f"或 reqs>=n（reqs 请求、前 n 个各 1 token）；否则行数/token 数错配致静默假覆盖"
    )
    sm = torch.zeros(max(n, 1), dtype=torch.int32)
    addrs = torch.tensor([bt.data_ptr()], dtype=torch.uint64)
    sm_addrs = torch.tensor([sm.data_ptr()], dtype=torch.uint64)
    strides = torch.tensor([stride], dtype=torch.int32)
    bsizes = torch.tensor([bs], dtype=torch.int32)
    circ_t = torch.tensor([1 if circ else 0], dtype=torch.int8)
    if reqs == 1:
        qsl = torch.tensor([0, n], dtype=torch.int64)  # 单请求 n token
    else:
        qsl = torch.arange(0, n + 1, dtype=torch.int64)  # n 请求各 1 token
    pos = torch.tensor(positions, dtype=torch.int64)
    tck._fused_groups_cpu_impl(
        n, n, qsl, pos, addrs, sm_addrs, strides, bsizes, circ_t,
        grid=(1, 2), HAS_CIRCULAR=circ, PAD_ID=-1,
    )
    return sm.detach().cpu().numpy() if isinstance(sm, torch.Tensor) else sm


# ---------------------------------------------------------------------------
# 正例：合法几何 ⟹ 开关开也不误报
# ---------------------------------------------------------------------------

def test_l1_legal_geometry_no_false_positive(monkeypatch):
    """合法几何（blk_idx < stride）⟹ 零观测（开关开也不误报）。

    几何 reqs=5, stride=4, 5 请求各 pos∈[0,63] ⟹ blk_idx = pos//32 ∈ {0,1} < 4。
    """
    tck = _load_tck(monkeypatch, strict=True)
    _run_v023(tck, reqs=5, stride=4, positions=[0, 32, 63, 64, 96])
    assert tck.oob_l1_count() == 0, "合法几何被误报"


# ---------------------------------------------------------------------------
# ★BLOCKER 回归门：列越界（非跨整表）必须被观测
# ---------------------------------------------------------------------------

def test_l1_column_overflow_observed_not_only_cross_table(monkeypatch):
    """★核心：列越界（req 不在最后一行）必须被观测——numpy 此时静默。

    几何 reqs=8, stride=2, 8 请求各 pos=64（blk_idx=2 >= stride=2）。
    numpy 只在第 8 个请求（行 14 列 2 = 摊平 16）跨整表时抛；
    L1 必须 8 个**全部**观测（拦下"摊平长度判据只报 1/8"的 BLOCKER）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    with pytest.raises(IndexError):
        # numpy 隐式行为仍在（L1 是观测层、不改读取）⟹ 最后一个抛
        _run_v023(tck, reqs=8, stride=2, positions=[64] * 8)
    # ★关键断言：抛之前已观测到 8 个（若用摊平长度判据只会观测到 ≤1 个）
    assert tck.oob_l1_count() == 8, (
        f"期望 8 个全部观测（列越界），实得 {tck.oob_l1_count()} —— "
        "若为 1 说明退化回'摊平长度'判据（BLOCKER 回归）"
    )


def test_l1_first_row_overflow_observed(monkeypatch):
    """★最小复现：第 0 请求列越界（numpy 完全静默）必须被观测。"""
    tck = _load_tck(monkeypatch, strict=True)
    _run_v023(tck, reqs=8, stride=2, positions=[64])  # 仅请求 0，blk_idx=2
    assert tck.oob_l1_count() == 1


# ---------------------------------------------------------------------------
# v0.30 fused 路径：faithful（观测 + 计算值仍 0，不 raise）
# ---------------------------------------------------------------------------

def test_l1_v030_observed_and_faithful_zero(monkeypatch):
    """v0.30 越界：观测 1 次 + 计算值 **faithful 返 0**（对齐真 kernel mask other=0）。

    ★A3（对抗 B 修复）：补**计算值断言** —— 真 v0.30 kernel 对越界 token 的块号
    `block_numbers` 被 `mask=window_offsets<stride` 掩成 0 ⟹ `slot_ids = 0*bs + s_off`
    = `s_off`。故越界 token 的 `sm[i]` 必须 = `0*bs + (pos % bs)`（**不是**真块号，
    也**不是** PAD_ID）。原用例只断言计数、未断言值 ⟹ 无法证明 faithful。
    """
    tck = _load_tck(monkeypatch, strict=True)
    sm = _run_v030(tck, reqs=1, stride=2, bs=32, positions=[64])  # b_idx=2 >= 2
    assert tck.oob_l1_count() == 1
    # pos=64, bs=32 ⟹ s_off=0；越界 ⟹ 块号 0 ⟹ sm = 0*32 + 0 = 0
    assert int(sm[0]) == 0, (
        f"faithful 语义被违反：越界 token 的 sm 应为 0*bs+s_off=0，实得 {int(sm[0])}"
    )


def test_l1_v030_legal_no_false_positive(monkeypatch):
    """v0.30 合法几何 ⟹ 零观测。

    ★A1 回归门（对抗 B）：**断言 3 个 token 全部被处理**（`sm` 计算值证明），
    防将来有人把 `_run_v030` 的 token 数改回 `1` ⟹ 只有 token 0 被处理而用例
    照样"绿"（静默假覆盖）。几何：单请求 3 token，positions=[0,32,63] ⟹
    `b_idx=0,1,1`；`sm[i] = b_idx*bs + pos%bs` = `[0, 32, 63]`（若只处理 token 0
    则 sm 为 `[0, 0, 0]`）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    sm = _run_v030(tck, reqs=1, stride=4, bs=32, positions=[0, 32, 63])
    assert tck.oob_l1_count() == 0
    assert list(sm) == [0, 32, 63], (
        f"3 个 token 未全部处理（A1 回归）：期望 sm=[0,32,63]，实得 {list(sm)}"
    )


def _run_v030_one_req_multi_token(tck, *, stride: int, bs: int,
                                  positions: list[int]) -> None:
    """跑 v0.30 fused CPU kernel（单请求、多 token ⟹ 真 kernel 的一个多块 tile）。

    `qsl=[0, n]` ⟹ num_reqs=1，该请求含 n 个 token（positions 长度 n）。
    `bt` 行数取 max(1, ceil(max(b_idx)+1, ...)) 并留足 stride 列，避免 numpy 抛
    （L1 是观测层、不改读取；本文件用足够大的表使越界**只观测不抛**）。
    """
    import torch

    tck._install_addr_registry()
    n = len(positions)
    max_bidx = max(p // bs for p in positions if p >= 0) + 1
    rows = max(stride, max_bidx + 1)
    bt = torch.arange(rows * stride, dtype=torch.int32).reshape(rows, stride)
    sm = torch.zeros(max(n, 1), dtype=torch.int32)
    addrs = torch.tensor([bt.data_ptr()], dtype=torch.uint64)
    sm_addrs = torch.tensor([sm.data_ptr()], dtype=torch.uint64)
    strides = torch.tensor([stride], dtype=torch.int32)
    bsizes = torch.tensor([bs], dtype=torch.int32)
    circ_t = torch.tensor([0], dtype=torch.int8)
    qsl = torch.tensor([0, n], dtype=torch.int64)  # ★单请求、n token
    pos = torch.tensor(positions, dtype=torch.int64)
    tck._fused_groups_cpu_impl(
        n, n, qsl, pos, addrs, sm_addrs, strides, bsizes, circ_t,
        grid=(1, 2), HAS_CIRCULAR=False, PAD_ID=-1,
    )


def test_l1_v030_multi_req_row_offset_used(monkeypatch):
    """★A4（对抗 B 修复）：多请求时 `row_off = req*stride` **真被使用**（取对各请求行）。

    此前的 v0.30 用例非单请求（reqs=1）即「n 请求但只 1 token」，均未证明多请求
    各行**独立取址**。本用例几何：`reqs=2`、两请求各 1 token、positions=`[0, 0]`
    （两者 b_idx 均 0），`bt = arange(2*stride).reshape(2, stride)` ⟹
      - req=0：`bt[0*stride + 0] = 0`    ⟹ `sm[0] = 0*bs + 0 = 0`
      - req=1：`bt[1*stride + 0] = stride`⟹ `sm[1] = stride*bs + 0`
    取 `stride=4, bs=32` ⟹ 期望 `sm=[0, 128]`。★若 mock 误用 `row_off=0`（或忽略
    req），`sm[1]` 会是 0 而非 128 ⟹ 本用例 FAIL（证明 `row_off` 承重）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    sm = _run_v030(tck, reqs=2, stride=4, bs=32, positions=[0, 0])
    assert tck.oob_l1_count() == 0, "本几何全合法，不应观测"
    assert list(sm) == [0, 4 * 32], (
        f"多请求 row_off 未被正确使用（A4 回归）：期望 sm=[0,128]，实得 {list(sm)}"
    )


def test_l1_v030_multiblock_tile_no_false_positive(monkeypatch):
    """★核心等价性门（1x_39 §3.3）：**多块 tile** 下 mock 单元素判据不误报。

    真 v0.30 kernel 对块表用窗口访问 `[base, base+W)`，`base = min(tile 内块号)`；
    本 mock 用单元素 `bt[req*stride + b_idx]`。§3.3 证二者**在"该 token 自身取到
    的块号 + 越界与否"这一层结果等价**（★措辞限定 A5：mock **无窗口**，不宣称
    "窗口逐操作等价"）：窗口经 `gather(window, b_idx-base)` **精确映回各 token
    自身块号** ⟹ 不存在"窗口从 base 起、把大块号 token 救回合法区"的假阳性。
    ★A2：本用例以**结构性同构几何**作为该推导的下游门（推导本身见 `1x_39` §3.3）。

    几何：**单请求**含 3 token、`bs=32`、positions=`[0, 96, 224]` ⟹ `b_idx=0,3,7`
    （一个 tile 跨块 0→7 的"多块 tile"）；`stride=8` ⟹ 全部 `b_idx < stride`
    ⟹ **必须零观测**。★若 mock 误用"窗口起点 base 与 b_idx 之比"等错判据，此处会误报。
    """
    tck = _load_tck(monkeypatch, strict=True)
    _run_v030_one_req_multi_token(tck, stride=8, bs=32, positions=[0, 96, 224])
    assert tck.oob_l1_count() == 0, (
        "多块 tile 合法几何被误报 —— §3.3 等价性被违反（出现了假阳性）"
    )


def test_l1_v030_multiblock_tile_overflow_still_observed(monkeypatch):
    """★等价性门（反面）：多块 tile 下**真越界**（`b_idx >= stride`）仍须被观测。

    与上例同构（单请求 3 token），改 positions=`[0, 128, 224]` ⟹ `b_idx=0,4,7`；
    `stride=4` ⟹ `b_idx=4` 与 `b_idx=7` 越界（`>= 4`）⟹ 期望**恰好 2 个**观测。
    ★证明等价性门**有区分度**：不是"恒零观测"（那会是假门）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    _run_v030_one_req_multi_token(tck, stride=4, bs=32, positions=[0, 128, 224])
    assert tck.oob_l1_count() == 2, (
        f"期望 2 个越界观测（b_idx=4,7 >= stride=4），实得 {tck.oob_l1_count()}"
    )


# ---------------------------------------------------------------------------
# 信息充分性闸门：stride 缺/非正 ⟹ 跳过（不猜不误报）
# ---------------------------------------------------------------------------

def test_l1_info_insufficient_skip(monkeypatch):
    """stride<=0（信息不足）⟹ 跳过、不观测、不误报。"""
    tck = _load_tck(monkeypatch, strict=True)
    tck._oob_l1_check("v023", stride=0, req=0, pos=64, blk_idx=2)
    tck._oob_l1_check("v023", stride=None, req=0, pos=64, blk_idx=2)
    assert tck.oob_l1_count() == 0


# ---------------------------------------------------------------------------
# ★B-5（对抗复核）：负 b_idx 行为边界（真 kernel = UB，旧 numpy 负索引 = 伪装合法）
# ---------------------------------------------------------------------------

def test_l1_v030_negative_pos_observed(monkeypatch):
    """v0.30 非 circ + 负 pos ⟹ b_idx<0 被观测（真 kernel 该处是 UB，mock 显式化）。

    真 v0.30 kernel 仅对 `is_circular & (pos < 0)` 写 PAD_ID（:216 之前
    `slot_ids = tl.where(is_circular & (pos < 0), PAD_ID, slot_ids)`）；**非 circ
    的负 pos** 落进 `tl.gather`（未定义行为）。mock 侧改为显式观测 + 计算值返 0
    （★比旧 `bt[row_off+b_idx]` 的 numpy 负索引"从后数"更接近 UB 语义）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    _run_v030(tck, reqs=2, stride=4, bs=32, positions=[-1])  # b_idx=-1//32=-1 <0
    assert tck.oob_l1_count() == 1, "负 b_idx 未被观测"


def test_l1_v023_negative_pos_observed(monkeypatch):
    """v0.23 负 pos ⟹ `blk_idx<0` 被观测（同 B-5；旧 numpy 负索引会静默读末尾块）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _run_v023(tck, reqs=1, stride=4, positions=[-1])  # blk_idx=-1 <0
    assert tck.oob_l1_count() == 1, "负 blk_idx 未被观测"


# ---------------------------------------------------------------------------
# ★B-2（对抗复核）：circular 组的**覆盖边界**（诚实声明：不在 L1 观测范围）
# ---------------------------------------------------------------------------

def test_l1_circular_group_not_observed_by_design(monkeypatch):
    """circ 组：`b_idx` 恒 0（token 只在窗口内），列边界判据**结构上不触发**。

    ★**诚实边界**（B-2）：L1 的判据轴是「列边界 `k >= stride`」，而 circ 组的
    真实越界面是「ring buffer window 环绕」——**不在 L1 轴内**。本用例**钉死**该
    边界（防有人误以为"L1 覆盖 circ 越界"），circ 越界若需覆盖须另立判据。
    真 v0.30 kernel 的 circ 分支同样 `block_indices = tl.where(is_circular, 0, pos//bs)`
    （:213）⟹ 真 kernel 对 circ 的列索引也恒 0。
    """
    tck = _load_tck(monkeypatch, strict=True)
    # 即便 pos 极大（远超任何 stride），circ 组也不应触发列边界观测
    _run_v030(tck, reqs=2, stride=4, bs=32, positions=[10_000], circ=True)
    assert tck.oob_l1_count() == 0, "circ 组不应被列边界判据观测（B-2 边界被违反）"


# ---------------------------------------------------------------------------
# 开关双向：关 ⟹ 零观测（零行为变化）
# ---------------------------------------------------------------------------

def test_l1_switch_off_no_observation(monkeypatch):
    """开关关 ⟹ 同一越界**零观测**（证明观测来自本层，非别处）。"""
    tck = _load_tck(monkeypatch, strict=False)
    # 仅请求 0（numpy 静默）⟹ 关时零观测、也不抛
    _run_v023(tck, reqs=8, stride=2, positions=[64])
    assert tck.oob_l1_count() == 0


# ---------------------------------------------------------------------------
# 账本落盘：MOCK_OOB_L1_LEDGER 逐条 JSONL
# ---------------------------------------------------------------------------

def test_l1_ledger_persisted(monkeypatch, tmp_path):
    """观测落盘到 MOCK_OOB_L1_LEDGER（跨进程可读的判据源）。

    ★账本含**两类**记录：1 行 `oob_l1_armed` 心跳（首次判据调用）+ N 行 `oob_l1`。
    """
    led = tmp_path / "oob_l1.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
    # 2 请求各 1 token，pos=64（blk_idx=2 >= stride=2）；表留足够行避免 numpy 抛
    _run_v023(tck, reqs=4, stride=2, positions=[64, 64])  # 两请求各越界
    assert led.exists(), "账本未落盘"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    oobs = [r for r in recs if r["event"] == "oob_l1"]
    arms = [r for r in recs if r["event"] == "oob_l1_armed"]
    assert len(oobs) == 2, f"期望 2 条 oob_l1，实得 {len(oobs)}"
    assert len(arms) == 1, f"期望恰好 1 条心跳（首调才写），实得 {len(arms)}"
    assert all(r["ver"] == "v023" for r in oobs)
    assert all(r["blk_idx"] >= r["stride"] for r in oobs)


# ---------------------------------------------------------------------------
# ★B-3（对抗复核）：武装心跳 —— 防 E2E 把"未武装"误读成"零越界 PASS"
# ---------------------------------------------------------------------------

def test_l1_heartbeat_written_when_armed_even_without_oob(monkeypatch, tmp_path):
    """合法几何（零越界）时，账本**仍有 1 行心跳** ⟹ E2E 可判「已跑且零越界」。

    这是 L8 门 PASS 分支的**唯一依据**（★防假 PASS：未武装时账本无心跳 ⟹ 判 NA）。
    """
    led = tmp_path / "oob_l1.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
    _run_v023(tck, reqs=5, stride=4, positions=[0, 32, 63, 64, 96])  # 全合法
    assert led.exists(), "合法几何也应写心跳"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    assert not [r for r in recs if r["event"] == "oob_l1"], "合法几何不应有 oob_l1"
    assert len([r for r in recs if r["event"] == "oob_l1_armed"]) == 1, "缺心跳"


def test_l1_no_heartbeat_when_disarmed(monkeypatch, tmp_path):
    """★防假 PASS 核心：开关**关** ⟹ 连心跳都不写（账本保持空）。

    否则 E2E 会把"没跑检查"误读为"零越界 PASS"。
    """
    led = tmp_path / "oob_l1.jsonl"
    led.write_text("")  # 模拟 E2E 的 `: >` 清空
    tck = _load_tck(monkeypatch, strict=False)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
    _run_v023(tck, reqs=8, stride=2, positions=[64])  # 越界，但开关关
    assert led.read_text().strip() == "", "开关关时不应写任何记录（含心跳）"


def test_l1_v030_heartbeat_written_when_armed_even_without_oob(monkeypatch, tmp_path):
    """★E2E 实测抓到的真缺陷回归门（2026-10-15）：v0.30 合法几何必须写心跳。

    **缺陷背景**：v0.30 侧原把 `_oob_l1_check` 包在
    `if b_idx < 0 or b_idx >= stride:` 内 ⟹ **心跳（写在 `_oob_l1_check` 内）
    只在越界时才写** ⟹ 合法几何（regress 档典型）零越界 ⟹ **心跳永不写** ⟹
    E2E L8 门误判 **NA**（实为"已武装且零越界"应 PASS）。
    ★v0.23 侧本就无条件调用（`:661`）⟹ 两版**不对称**，本门钉死对称性。

    几何：v0.30 合法（b_idx=0,1,1 < stride=4）⟹ 期望 1 行心跳 + 0 行 oob_l1。
    ★反证：`test_cf_l1_v030_heartbeat_position_is_loadbearing`（把调用重新包回
    `if` 内 ⟹ 本用例 FAIL）。
    """
    led = tmp_path / "oob_l1.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
    _run_v030(tck, reqs=1, stride=4, bs=32, positions=[0, 32, 63])  # 全合法
    assert led.exists(), "v0.30 合法几何也应写心跳（E2E L8 PASS 分支的唯一依据）"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    assert not [r for r in recs if r["event"] == "oob_l1"], "合法几何不应有 oob_l1"
    assert len([r for r in recs if r["event"] == "oob_l1_armed"]) == 1, (
        "v0.30 缺心跳 ⟹ 回归：`_oob_l1_check` 又被包回越界分支内（E2E 会误判 NA）"
    )


def test_l1_v030_oob_still_writes_heartbeat_plus_observation(monkeypatch, tmp_path):
    """v0.30 越界几何：账本 = 1 行心跳 + N 行 oob_l1（心跳与观测并存，非二选一）。"""
    led = tmp_path / "oob_l1.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
    _run_v030(tck, reqs=1, stride=2, bs=32, positions=[64])  # b_idx=2 >= 2 越界
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    assert len([r for r in recs if r["event"] == "oob_l1"]) == 1, "应有 1 行越界观测"
    assert len([r for r in recs if r["event"] == "oob_l1_armed"]) == 1, "应恰有 1 行心跳"


# ---------------------------------------------------------------------------
# 反证：改坏判据 ⟹ 用例必须 FAIL（证明区分度）
# ---------------------------------------------------------------------------

def _reverse_proof_mutate(old: str, new: str) -> None:
    """把 triton_cpu_kernels.py 的判据体精确替换（反证用）；调用方负责还原。"""
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    src = p.read_text()
    assert old in src, f"反证锚点在源码中不存在（行号漂移？）：{old!r}"
    p.write_text(src.replace(old, new, 1))


def test_cf_l1_2_flattened_predicate_would_miss(monkeypatch):
    """CF-L1-2：把判据从 `blk_idx >= stride` 改回"摊平长度"⟹ 列越界漏报。

    这是 BLOCKER 的回归门：证明"列边界"判据是**承重**的（换了就抓不到）。
    """
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    orig = p.read_text()
    bak = p.with_suffix(".py.l1bak")
    bak.write_text(orig)
    try:
        # 退化：把列边界检查改成"只有跨整表（拿不到 flatten 长度时用 0 跳过）"
        # 用最直接的方式：让 _oob_l1_check 只对 blk_idx 极大时报警（模拟摊平语义）
        _reverse_proof_mutate(
            "    if blk_idx < 0 or blk_idx >= st:",
            "    if blk_idx < 0 or blk_idx >= 1_000_000:  # 反证：退化为'几乎不报'",
        )
        tck = _load_tck(monkeypatch, strict=True)
        # ★B-4（对抗复核）：`importlib.reload` 会**重置**模块级 `_OOB_L1_COUNT`
        #   为 0 ⟹ 直接断言 `==0` 无法区分「退化生效」与「reload 假象」。
        #   正解 = reload 后**显式 reset**，再跑越界 ⟹ `==0` 只可能是退化所致。
        tck.reset_oob_l1_count()
        _run_v023(tck, reqs=8, stride=2, positions=[64])  # 请求 0 列越界
        assert tck.oob_l1_count() == 0, "反证未生效：退化后仍观测到了"
    finally:
        bak_text = bak.read_text()
        p.write_text(bak_text)
        bak.unlink()
    # 还原后必须恢复区分度（同样 reload+reset，排除重置假象）
    tck2 = _load_tck(monkeypatch, strict=True)
    tck2.reset_oob_l1_count()
    _run_v023(tck2, reqs=8, stride=2, positions=[64])
    assert tck2.oob_l1_count() == 1, "还原后未恢复观测能力"


def test_cf_l1_3_v030_stride_bound_is_loadbearing(monkeypatch):
    """CF-L1-3：把 v0.30 判据界从 `stride` 改回 `bt.shape[0]`（摊平）⟹ 漏报。

    证明 v0.30 faithful 用的是 stride（列）而非摊平长度。
    """
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    orig = p.read_text()
    bak = p.with_suffix(".py.l1bak2")
    bak.write_text(orig)
    try:
        # 把 v0.30 的列边界判据退化为"恒不报"（模拟用摊平长度的宽松语义）
        # ★注：v0.30 侧 `_oob_l1_check` 现为**无条件调用**（缩进 16 空格；见
        #   `triton_cpu_kernels.py` 该行上方 ★★ 注释）。
        _reverse_proof_mutate(
            '                _oob_l1_check("v030", stride=stride, req=req, pos=pos,',
            '                _oob_l1_check("v030", stride=1_000_000, req=req, pos=pos,',
        )
        tck = _load_tck(monkeypatch, strict=True)
        # ★B-4：reload 重置计数 ⟹ 显式 reset 后再跑，排除「重置假象」（同 CF-L1-2）。
        tck.reset_oob_l1_count()
        _run_v030(tck, reqs=1, stride=2, bs=32, positions=[64])
        assert tck.oob_l1_count() == 0, "反证未生效"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    tck2 = _load_tck(monkeypatch, strict=True)
    tck2.reset_oob_l1_count()
    _run_v030(tck2, reqs=1, stride=2, bs=32, positions=[64])
    assert tck2.oob_l1_count() == 1, "还原后未恢复观测能力"


def test_cf_a4_row_offset_is_loadbearing(monkeypatch):
    """CF-A4（对抗 B）：把 `row_off = req * stride` 改坏（`req * 0`）⟹ A4 用例 FAIL。

    证明"多请求各行独立取址"的判据**承重**（不是恒过的假门）。
    """
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    orig = p.read_text()
    bak = p.with_suffix(".py.l1bak3")
    bak.write_text(orig)
    try:
        _reverse_proof_mutate(
            "            row_off = req * stride",
            "            row_off = req * 0  # 反证 A4：忽略 req",
        )
        tck = _load_tck(monkeypatch, strict=True)
        sm = _run_v030(tck, reqs=2, stride=4, bs=32, positions=[0, 0])
        assert list(sm) != [0, 4 * 32], "反证未生效：改坏 row_off 后 sm 仍正确"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    # 还原后恢复正确性
    tck2 = _load_tck(monkeypatch, strict=True)
    sm2 = _run_v030(tck2, reqs=2, stride=4, bs=32, positions=[0, 0])
    assert list(sm2) == [0, 4 * 32], "还原后 row_off 仍不正确"


def test_cf_l1_v030_heartbeat_position_is_loadbearing(monkeypatch, tmp_path):
    """CF-L1-v030-HB（E2E 实测缺陷）：把 v0.30 的 `_oob_l1_check` **重新包回
    `if b_idx<0 or b_idx>=stride` 内** ⟹ 合法几何心跳用例 FAIL。

    证明"无条件调用（心跳承重）"是真判据，不是装饰。
    """
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    orig = p.read_text()
    bak = p.with_suffix(".py.l1bak4")
    bak.write_text(orig)
    try:
        old = ('                _oob_l1_check("v030", stride=stride, req=req, pos=pos,\n'
               '                              blk_idx=b_idx, extra={"bs": bs, "circ": circ})\n'
               '                blk = int(bt[row_off + b_idx]) if 0 <= b_idx < stride else 0')
        new = ('                if b_idx < 0 or b_idx >= stride:  # 反证：包回越界分支\n'
               '                    _oob_l1_check("v030", stride=stride, req=req, pos=pos,\n'
               '                                  blk_idx=b_idx, extra={"bs": bs, "circ": circ})\n'
               '                blk = int(bt[row_off + b_idx]) if 0 <= b_idx < stride else 0')
        assert old in orig, "反证锚点缺失（v0.30 调用行漂移）"
        _reverse_proof_mutate(old, new)
        led = tmp_path / "oob_l1_cf.jsonl"
        tck = _load_tck(monkeypatch, strict=True)
        monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led))
        _run_v030(tck, reqs=1, stride=4, bs=32, positions=[0, 32, 63])  # 合法
        recs = ([json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
                if led.exists() else [])
        arms = [r for r in recs if r["event"] == "oob_l1_armed"]
        assert len(arms) == 0, (
            f"反证未生效：包回越界分支后合法几何竟仍有 {len(arms)} 行心跳"
        )
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    # 还原后心跳恢复
    led2 = tmp_path / "oob_l1_cf2.jsonl"
    tck2 = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L1_LEDGER", str(led2))
    _run_v030(tck2, reqs=1, stride=4, bs=32, positions=[0, 32, 63])
    recs2 = [json.loads(ln) for ln in led2.read_text().splitlines() if ln.strip()]
    assert len([r for r in recs2 if r["event"] == "oob_l1_armed"]) == 1, "还原后心跳未恢复"
