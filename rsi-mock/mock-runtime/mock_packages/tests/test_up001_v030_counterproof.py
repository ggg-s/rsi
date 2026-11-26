"""UP-001 在 v0.30 下的**独立反证**（2026-10-13，主人 id:a4mg7o「v0.30 是否有 UP-001 问题」+ id:5amonb「两件都做」）。

## 要证明什么（反证的结构）

UP-001 是 **v0.23** 的缺陷：压缩组（DSV4 `compress_ratio=4`）的 block table **列数**
按 `compress_ratio` 缩小（`vllm_ascend/worker/block_table.py:47`
`max_num_blocks_per_req = max(cdiv(mnb, compress_ratio), 1)`），但 slot-mapping kernel
的 `virtual_block_size` **未乘** `compress_ratio`
（`vllm/v1/worker/block_table.py:357` `block_size * TOTAL_CP_WORLD_SIZE`）
⟹ 除数（`virtual_block_size`，大）与被除数口径（列数，小）**错配**
⟹ 当序列总长跨过「第二块边界」（`positions >= cols * block_size = MML/cr`）时
`blk_idx = pos // virtual_block_size` **越出列数** ⟹ `IndexError`（真机 = 静默越界读）。

**v0.30 换了实现**（不是改那行公式）：走
`vllm_ascend/ops/triton/compute_slot_mapping.py` 的
`_compute_slot_mapping_fused_groups[_adaptive]_kernel`，用 **per-group 的 `block_size`**
（= 该组 `BlockTable.block_size` = kernel_block_size）算 `blk_idx = pos // bs`，
且列数按 `blocks_per_kv_block` 放大 ⟹ 除数/被除数**同口径** ⟹ **结构性不越界**。

## 本测试的判据（区分度来源）

同一份**v0.23 会越界的几何**（列数已按 cr 缩小），分别喂两个 CPU kernel：

1. **v0.23 kernel**（`_compute_slot_mapping_cpu`，`COMPRESS_RATIO=1`）：
   `virtual_block_size = bs`（未缩放）而列数已缩小 ⟹ `blk_idx` 越过列数
   ⟹ **必 `IndexError`**（复现缺陷）。
2. **v0.30 kernel**（`_fused_groups_cpu_impl`，per-group `bs`）：
   除数是 per-group bs，与被除数同口径 ⟹ **不崩**，且 slot 值经**权威公式**自校验正确。

★**两个 kernel 都是 mock 里**真机（容器）**实际注册**的实现
（`_CPU_KERNELS["_compute_slot_mapping_kernel"]` / `["_compute_slot_mapping_fused_groups_kernel"]`），
不是本测试另写的替身 ⟹ 验的是 mock 真跑的路径（对齐 feedback memory「禁拿 mock 验 mock 自身」
—— 但此处 kernel 是 mock **对真 triton kernel 的逐行等价实现**，判据源是**真源码公式**，
非 mock 自证）。

★**权威公式（真源码，亲验）**：
  - v0.23：`slot = block_table[pos // vbs] * bs + pos % vbs`（`vbs = bs * cr` 才是自洽的；
    真源码漏乘 cr ⟹ 缺陷）。
  - v0.30：`blk_idx = pos // bs`（per-group bs）；`slot = blk * bs + pos % bs`
    （`compute_slot_mapping.py:195/207`）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_up001_v030_counterproof.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_MOCK = _REPO / "mock_packages"
if str(_MOCK) not in sys.path:
    sys.path.insert(0, str(_MOCK))

torch = pytest.importorskip("torch")

from mock_torch_npu import triton_cpu_kernels as tck  # noqa: E402


# ---------------------------------------------------------------------------
# 几何构造：DSV4 hybrid 压缩组（v0.23 会越界的那一组）
# ---------------------------------------------------------------------------
# 真几何（亲验 v0.30 容器源码 / 本仓 memory `mock_910b_iv_cache_geometry`）：
#   DSV4 block_sizes = [32, 32, 32, 32, 2, 8]，compress_ratio 组 = cr=4 的主 mla 组。
# 简化到单组测试：取压缩组 bs=32、cr=4。
_BS = 32          # kernel_block_size（每块 32 token）
_CR = 4           # compress_ratio（列数按此缩小）
_COLS = 2         # ★v0.23 缩小后的列数（= cdiv(MML/bs, cr) 的一个代表值）
# 越界点：pos >= _COLS * _BS = 64 ⟹ blk_idx = pos // 32 >= 2 = _COLS ⟹ 越出（v0.23）


def _build_block_table(cols: int, blk_nums: list[int]) -> torch.Tensor:
    """一维 flat block table（1 行 × cols 列），值是物理块号。"""
    return torch.tensor(blk_nums, dtype=torch.int64)


# ---------------------------------------------------------------------------
# 1) v0.23 kernel：复现 UP-001（列数缩小 + vbs 未缩放 ⟹ 越界 IndexError）
# ---------------------------------------------------------------------------


class TestV023KernelReproducesUP001:
    """v0.23 路径（`_compute_slot_mapping_cpu`）在缩小列数的几何下**必越界**。"""

    def test_v023_kernel_raises_indexerror_when_crossing_2nd_block(self):
        """pos 跨过第二块边界（= cols*bs）⟹ v0.23 kernel `IndexError`（复现 UP-001）。

        ★这是**缺陷复现**用例：证明 mock 里 v0.23 kernel 确实保留越界行为
        （无 clamp）⟹ 与真机 v0.23 语义一致（真机越界=静默读，mock=numpy 边界检查抛异常）。
        """
        # 1 行 × _COLS 列；物理块号 [10, 11]
        bt = _build_block_table(_COLS, [10, 11])
        n_tok = _COLS * _BS + 1  # = 65 ⟹ 最后一位 pos=64 越界（64//32 = 2 >= _COLS=2）
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(n_tok, dtype=torch.int32)
        slot_mapping = torch.full((n_tok,), -1, dtype=torch.int32)

        with pytest.raises(IndexError):
            tck._compute_slot_mapping_cpu(
                n_tok, n_tok, qsl, positions, bt,
                block_table_stride=_COLS,      # 行 stride = 列数
                block_size=_BS,
                slot_mapping_ptr=slot_mapping,
                grid=(2,),                      # num_reqs + 1 = 2
                COMPRESS_RATIO=1,               # ★v0.23 真源码不乘 cr ⟹ 传 1 复现
            )

    def test_v023_kernel_ok_within_columns(self):
        """**反假阳性**：pos 不越界（< cols*bs）时 v0.23 kernel 正常无异常。

        证明 IndexError 是**越界特有**，不是该 kernel 恒崩 ⟹ 用例有区分度。
        """
        bt = _build_block_table(_COLS, [10, 11])
        n_tok = _COLS * _BS  # = 64 ⟹ 最大 pos=63，63//32 = 1 < _COLS=2 ⟹ 不越界
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(n_tok, dtype=torch.int32)
        slot_mapping = torch.full((n_tok,), -1, dtype=torch.int32)

        tck._compute_slot_mapping_cpu(
            n_tok, n_tok, qsl, positions, bt,
            block_table_stride=_COLS, block_size=_BS,
            slot_mapping_ptr=slot_mapping, grid=(2,), COMPRESS_RATIO=1,
        )
        # 权威公式（v0.23，vbs=bs 未缩放、且当前位置未越界 ⟹ 公式自洽）
        assert int(slot_mapping[0]) == 10 * _BS + 0
        assert int(slot_mapping[31]) == 10 * _BS + 31
        assert int(slot_mapping[32]) == 11 * _BS + 0
        assert int(slot_mapping[63]) == 11 * _BS + 31


# ---------------------------------------------------------------------------
# 2) v0.30 kernel：同一几何**不崩** + slot 值经权威公式自校验
# ---------------------------------------------------------------------------


def _install_addr_registry() -> None:
    """装 addr→tensor 注册表（fused-groups kernel 需要把 uint64 data_ptr 解回张量）。"""
    tck._install_addr_registry()


def _run_fused_groups(
    bt: torch.Tensor, n_tok: int, qsl: torch.Tensor, positions: torch.Tensor,
    bs: int, stride: int, max_tok: int | None = None,
) -> torch.Tensor:
    """按真源码调用形态（addr 数组）驱动 `_fused_groups_cpu_impl`，返回 slot_mapping。

    完全对齐 `vllm_ascend/worker/block_table.py:422-441` 的构造：
      `_fused_block_table_addrs = [bt.data_ptr()]`（uint64）
      `_fused_slot_mapping_addrs = [sm.data_ptr()]`
      `_fused_block_table_strides = [bt.stride(0)]`
      `_fused_block_sizes = [bt.block_size]`

    ``max_tok`` 默认 = ``n_tok``；给更大值可测 pad program（尾部写 PAD_ID）。
    """
    _install_addr_registry()
    _max = int(max_tok) if max_tok is not None else int(n_tok)
    slot_mapping = torch.full((_max,), -1, dtype=torch.int32)
    bt_addrs = torch.tensor([bt.data_ptr()], dtype=torch.uint64)
    sm_addrs = torch.tensor([slot_mapping.data_ptr()], dtype=torch.uint64)
    strides = torch.tensor([stride], dtype=torch.int64)
    b_sizes = torch.tensor([bs], dtype=torch.int32)
    circs = torch.tensor([0], dtype=torch.int32)

    tck._fused_groups_cpu_impl(
        n_tok, _max, qsl, positions,
        bt_addrs, sm_addrs, strides, b_sizes, circs,
        grid=(1, 1),
        HAS_CIRCULAR=False,
        PAD_ID=-1,
    )
    return slot_mapping


class TestV030KernelEliminatesUP001:
    """v0.30 路径（`_fused_groups_cpu_impl`）在同一几何下**不崩**且值正确。"""

    def test_v030_kernel_no_error_on_same_geometry(self):
        """★核心判据：v0.23 越界的同一几何，v0.30 kernel **不抛异常**。

        v0.30 用 per-group `bs` 算 `b_idx = pos // bs`，且列数按 `blocks_per_kv_block`
        放大（本测试给足列数 = `ceil(pos_max/bs)+1`）⟹ 除数/被除数同口径 ⟹ 无越界。
        """
        # v0.30 的列数 = 放大后的（这里给 3 列，覆盖 pos 到 64 ⟹ b_idx 最大 2）
        cols = 3
        bt = _build_block_table(cols, [10, 11, 12])
        n_tok = _COLS * _BS + 1  # = 65，pos=64 ⟹ b_idx = 64//32 = 2 < cols=3 ⟹ 安全
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(n_tok, dtype=torch.int32)

        sm = _run_fused_groups(bt, n_tok, qsl, positions, _BS, stride=cols)
        # 权威公式（v0.30）：slot = block_table[pos//bs] * bs + pos % bs
        for p in (0, 31, 32, 63, 64):
            blk = int(bt[p // _BS])
            assert int(sm[p]) == blk * _BS + (p % _BS), \
                f"pos={p}: 期望 {blk * _BS + p % _BS}，实得 {int(sm[p])}"

    def test_v030_kernel_clamps_beyond_table(self):
        """★防御性判据：即便 b_idx 真越出 flat table，v0.30 kernel **clamp 不崩**。

        真 kernel 用 triton 指针算术（越界=静默读）；mock 显式 clamp 到 0
        （`bt[row+b_idx] if (row+b_idx) < bt.shape[0] else 0`）
        ⟹ **不抛 `IndexError`**（与 v0.23 kernel 的关键差别）。
        """
        # 只给 2 列，但构造 pos 使 b_idx=2（越出）⟹ 触发 clamp 分支
        cols = 2
        bt = _build_block_table(cols, [10, 11])
        n_tok = _COLS * _BS + 1  # pos=64 ⟹ b_idx=2 >= cols=2 ⟹ 走 clamp
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(n_tok, dtype=torch.int32)

        sm = _run_fused_groups(bt, n_tok, qsl, positions, _BS, stride=cols)
        # 越界位置 clamp 到 blk=0 ⟹ slot = 0 * bs + pos%bs = pos % bs
        assert int(sm[64]) == 0 * _BS + (64 % _BS) == 0, \
            f"越界位应 clamp 到 blk=0，实得 {int(sm[64])}"

    def test_v030_kernel_pads_tail(self):
        """v0.30 kernel 的 pad program：`sm[num_tokens:max_num_tokens]` 写 PAD_ID。"""
        cols = 3
        bt = _build_block_table(cols, [10, 11, 12])
        n_tok = 65
        max_tok = 72  # 尾部 7 位是 padding
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(max_tok, dtype=torch.int32)

        sm = _run_fused_groups(bt, n_tok, qsl, positions, _BS, stride=cols, max_tok=max_tok)
        # 尾部 [65:72) 应为 PAD_ID=-1
        assert all(int(sm[i]) == -1 for i in range(n_tok, max_tok)), \
            f"尾部未 pad：{[int(sm[i]) for i in range(n_tok, max_tok)]}"


# ---------------------------------------------------------------------------
# 3) 差分对照：同几何、两 kernel 行为**分叉**（一崩一不崩）—— 区分度铁证
# ---------------------------------------------------------------------------


class TestDifferential:
    """同几何下 v0.23 kernel 崩、v0.30 kernel 不崩 ⟹ 两版本**行为可分**。"""

    def test_differential_same_geometry_v023_crashes_v030_ok(self):
        """v0.23 列数=2 越界崩；v0.30 列数=3（放大后）同 positions 不崩。

        ★这是「v0.30 换了实现、结构性消除 UP-001」的**差分铁证**：
        根因不是"同一 kernel 变宽容"，而是**列数与除数的口径统一**
        （v0.30 把列放大 `blocks_per_kv_block`，kernel 用 per-group bs）。
        """
        n_tok = _COLS * _BS + 1  # 65，跨第二块边界
        qsl = torch.tensor([0, n_tok], dtype=torch.int32)
        positions = torch.arange(n_tok, dtype=torch.int32)

        # v0.23：列数缩小=2 ⟹ 越界崩
        bt_v023 = _build_block_table(_COLS, [10, 11])
        sm_v023 = torch.full((n_tok,), -1, dtype=torch.int32)
        with pytest.raises(IndexError):
            tck._compute_slot_mapping_cpu(
                n_tok, n_tok, qsl, positions, bt_v023,
                block_table_stride=_COLS, block_size=_BS,
                slot_mapping_ptr=sm_v023, grid=(2,), COMPRESS_RATIO=1,
            )

        # v0.30：列数放大=3（`blocks_per_kv_block` 效应）⟹ 同 positions 不崩
        bt_v030 = _build_block_table(3, [10, 11, 12])
        sm_v030 = _run_fused_groups(bt_v030, n_tok, qsl, positions, _BS, stride=3)
        assert int(sm_v030[64]) == 12 * _BS + 0, \
            f"pos=64 应落块 12（12*32+0=384），实得 {int(sm_v030[64])}"


# ---------------------------------------------------------------------------
# 4) 契约锁：两 kernel 仍在 mock 注册表里（防被删/改口径）
# ---------------------------------------------------------------------------


class TestRegistrationContract:
    """锁死两个 kernel 都注册在 `_CPU_KERNELS`（对齐 v0.30 双注册 B19c）。"""

    def test_v023_kernel_registered(self):
        assert "_compute_slot_mapping_kernel" in tck._CPU_KERNELS

    def test_v030_fused_groups_kernels_registered(self):
        assert "_compute_slot_mapping_fused_groups_kernel" in tck._CPU_KERNELS
        assert "_compute_slot_mapping_fused_groups_adaptive_kernel" in tck._CPU_KERNELS

    def test_v023_kernel_is_unclamped_but_v030_clamps(self):
        """★判据级：v0.23 实现在 :280 无 clamp；v0.30 实现在 fused kernel 有 clamp。

        源码级断言（防有人把 v0.23 也加 clamp ⟹ 掩盖缺陷复现能力）。

        ★2026-10-14（层 L1，任务 #343）修正：v0.30 的 clamp 界由
        `(row_off + b_idx) < bt.shape[0]`（**摊平长度**）改为
        `0 <= b_idx < stride`（**列边界**）—— faithful 对齐真 v0.30 kernel
        （`compute_slot_mapping.py:216-219` 的 `mask = ... < block_table_stride,
        other=0`，界是 **stride**）。行为仍是"越界返 0"（结构性吸收不变）。
        ★v0.23 保持**无 clamp**（保 UP-001 缺陷复现能力）不变。
        """
        src = Path(tck.__file__).read_text(encoding="utf-8")
        # v0.23：`blk_num = int(bt[row_off + blk_idx])`（无 clamp ⟹ 保缺陷复现）
        assert "blk_num = int(bt[row_off + blk_idx])" in src
        # v0.30：clamp 界 = 列边界 `0 <= b_idx < stride`（faithful 真 kernel mask）
        assert "int(bt[row_off + b_idx]) if 0 <= b_idx < stride else 0" in src
