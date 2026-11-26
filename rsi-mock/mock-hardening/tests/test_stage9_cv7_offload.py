"""阶段 9 / O1：offload（CPU↔NPU）通路校验（主人 2026-09-24 决策补齐档 1/2/3）。

**背景（主代理亲验真源码）**：

PD 分离 + CPU offload 同时存在时，KV 有**两条独立通路**（`multi_connector.py:297`
`save_kv_layer` 对子连接器**广播**，非串行多跳）：

- **Mooncake**：P→D 跨进程网络传输 —— 已由 CV7（结构）/CV1（内容）/CV2·CV4b 覆盖；
- **SimpleCPUOffload**：**本机 NPU↔CPU** 二级缓存（换入换出）—— 此前校验钩子
  **已接好但为空桩**（`p4_ops.cv1_batch` / `cv2_identity` 恒返 `True`）⟹ **无实际校验**。

主人质疑"**vllm 代码在 offload 环节出 bug 时 mock 抓不到**"—— **成立**，本节补齐。

**三档判据（真源码来源 `npu_mem_ops.py:36 build_params` / `:64 copy_blocks`）**::

    src_bases[i] = src_caches[i].data_ptr()      # 每段基址
    bpb[i]       = src_caches[i].stride(0) * el  # 每块字节数
    ptr(i, blk)  = base[i] + blk * bpb[i]        # swap_blocks_batch 的指针
    sizes        = bpb 广播到 (num_sub_tensors × n)

- **档1（CV4c）**：指针必须落在**块网格**内（`base + k*bpb`，`0<=k<num_blocks`）；
- **档2（CV1c）**：D2H/H2D 搬的**字节内容**必须一致（逐字节，报首个差异偏移）；
- **档3**：`register_kv_caches` 时登记**段几何**（base/bpb/num_blocks + 张量对象）。

**方向语义**（真源码 `copy_backend.py:59-60` 预建两套 params）：
0=H2D（src=CPU/dst=NPU）、1=D2H（src=NPU/dst=CPU）。
"""

from __future__ import annotations

import uuid

import pytest

import hardening as mv
from mock_torch_npu import p4_ops


# ============================================================
# 测试辅助：构造**真形态**的 offload 段（模拟 `register_kv_caches` 之后的内部状态）
# ============================================================

class _FakeSeg:
    """模拟 offload worker 的 `gpu_kv_caches` / `cpu_kv_caches` 里的一个视图张量。

    真源码 `_build_block_views` 返回 `[num_blocks, page_size_bytes]` 的 int8 视图
    （`worker.py:196/223`），本类复刻该形态（`data_ptr` / `shape[0]` / `stride(0)`
    / `element_size`）。
    """

    def __init__(self, num_blocks: int, block_bytes: int, fill: int = 0):
        self._buf = bytearray([fill] * (num_blocks * block_bytes))
        self._num_blocks = num_blocks
        self._block_bytes = block_bytes

    @property
    def shape(self):
        return (self._num_blocks, self._block_bytes)

    def stride(self, _dim: int = 0) -> int:
        return self._block_bytes if _dim == 0 else 1

    def element_size(self) -> int:
        return 1

    def data_ptr(self) -> int:
        return id(self._buf)

    # 供 `cv1_offload` 的 `_seg_block_view` 取 memoryview
    def __buffer__(self, flags: int):  # Python 3.12 buffer protocol
        return memoryview(self._buf)

    def write_block(self, blk: int, data: bytes) -> None:
        off = blk * self._block_bytes
        self._buf[off:off + len(data)] = data

    def read_block(self, blk: int) -> bytes:
        off = blk * self._block_bytes
        return bytes(self._buf[off:off + self._block_bytes])


def _install_segments(gpu_segs, cpu_segs, direction):
    """按真形态登记段几何（与 `_register_offload_segments` 一致的两槽布局）。"""
    def _to_slots(caches):
        return [{"name": f"s{i}", "base": t.data_ptr(),
                 "bpb": t.stride(0) * t.element_size(),
                 "num_blocks": t.shape[0], "tensor": t}
                for i, t in enumerate(caches)]

    mv.reset_violations()
    mv.record_offload_segments("src", _to_slots(cpu_segs))       # H2D: src=CPU
    mv.record_offload_segments("dst", _to_slots(gpu_segs))       # H2D: dst=NPU
    mv.record_offload_segments("src_npu", _to_slots(gpu_segs))   # D2H: src=NPU
    mv.record_offload_segments("dst_cpu", _to_slots(cpu_segs))   # D2H: dst=CPU


@pytest.fixture(autouse=True)
def _clean():
    mv.reset_violations()
    mv.set_enabled(True)
    yield
    mv.reset_violations()


# ============================================================
# 档 1（CV4c）：指针落块网格 —— 地址判据
# ============================================================

def test_offload_ptrs_on_block_grid_pass():
    """H2D：指针 = base + blk*bpb（网格内）⟹ 放行。"""
    gpu = [_FakeSeg(4, 64)]
    cpu = [_FakeSeg(4, 64)]
    _install_segments(gpu, cpu, 0)
    src = [cpu[0].data_ptr() + 1 * 64]
    dst = [gpu[0].data_ptr() + 2 * 64]
    assert mv.cv4_batch_addressing(src, dst, [64], 0) is True
    assert mv.get_violations() == []


def test_offload_ptr_off_grid_caught():
    """H2D：指针**非块边界**（+1）⟹ 地址判据必须报（真源码只产生 base+k*bpb）。"""
    gpu = [_FakeSeg(4, 64)]
    cpu = [_FakeSeg(4, 64)]
    _install_segments(gpu, cpu, 0)
    src = [cpu[0].data_ptr() + 1 * 64 + 1]     # ← 非块边界
    dst = [gpu[0].data_ptr() + 2 * 64]
    with pytest.raises(mv.ValidationError):
        mv.cv4_batch_addressing(src, dst, [64], 0)
    v = mv.get_violations()
    assert v and "CV4c" in v[-1]["kind"]


def test_offload_ptr_block_index_out_of_range_caught():
    """H2D：块号越界（blk >= num_blocks）⟹ 必须报。"""
    gpu = [_FakeSeg(4, 64)]
    cpu = [_FakeSeg(4, 64)]
    _install_segments(gpu, cpu, 0)
    src = [cpu[0].data_ptr() + 9 * 64]          # 9 >= num_blocks(4)
    dst = [gpu[0].data_ptr()]
    with pytest.raises(mv.ValidationError):
        mv.cv4_batch_addressing(src, dst, [64], 0)


def test_offload_addr_skips_when_no_segments():
    """信息充分性闸门：未登记段 ⟹ 跳过（不猜不误报）。"""
    mv.reset_violations()
    assert mv.cv4_batch_addressing([0x1000], [0x2000], [64], 0) is True
    assert mv.get_violations() == []


# ============================================================
# 档 2（CV1c）：内容一致性 —— 逐字节
# ============================================================

def test_offload_content_match_passes():
    """H2D：搬过去的内容 == 源 ⟹ 放行。"""
    gpu = [_FakeSeg(4, 8)]
    cpu = [_FakeSeg(4, 8)]
    cpu[0].write_block(1, b"KVDATA\x00\x00")
    _install_segments(gpu, cpu, 0)
    gpu[0].write_block(2, b"KVDATA\x00\x00")     # 目标已与源一致
    src = [cpu[0].data_ptr() + 1 * 8]
    dst = [gpu[0].data_ptr() + 2 * 8]
    assert mv.cv1_offload(src, dst, [8], 0) is True
    assert mv.get_violations() == []


def test_offload_content_mismatch_caught():
    """H2D：目标字节与源不一致 ⟹ **必须报**（这是主人要的"vllm offload 搬错"）。"""
    gpu = [_FakeSeg(4, 8)]
    cpu = [_FakeSeg(4, 8)]
    cpu[0].write_block(1, b"GOODKV\x00\x00")
    _install_segments(gpu, cpu, 0)
    gpu[0].write_block(2, b"BAD_KV\x00\x00")     # ← 内容错（长度对）
    src = [cpu[0].data_ptr() + 1 * 8]
    dst = [gpu[0].data_ptr() + 2 * 8]
    with pytest.raises(mv.ValidationError):
        mv.cv1_offload(src, dst, [8], 0)
    v = mv.get_violations()
    assert v and "CV1c" in v[-1]["kind"]
    assert "首处差异" in v[-1]["detail"]          # 断言报告文本（诊断质量）


def test_offload_content_d2h_direction_uses_correct_slots():
    """D2H（1=NPU→CPU）：必须用 `src_npu`/`dst_cpu` 槽，且内容错要报。

    ★反证意义：若 `_offload_slots_for_direction` 对 D2H 用错槽（拿 H2D 的
    CPU/NPU 槽），地址判据会因"指针不在该槽网格"而跳过 ⟹ 本用例**抓不到内容错**
    ⟹ 把方向槽搞坏即 FAIL。
    """
    gpu = [_FakeSeg(4, 8)]
    cpu = [_FakeSeg(4, 8)]
    gpu[0].write_block(3, b"NPUDATA\x00")
    _install_segments(gpu, cpu, 0)
    cpu[0].write_block(1, b"CORRUPT\x00")        # ← CPU 侧内容错（D2H 未搬对）
    src = [gpu[0].data_ptr() + 3 * 8]            # NPU 块 3
    dst = [cpu[0].data_ptr() + 1 * 8]            # CPU 块 1
    with pytest.raises(mv.ValidationError):
        mv.cv1_offload(src, dst, [8], 1)
    assert "CV1c" in mv.get_violations()[-1]["kind"]


def test_offload_content_skips_without_segments():
    """信息充分性闸门：未登记 ⟹ 跳过。"""
    mv.reset_violations()
    assert mv.cv1_offload([0x11], [0x22], [8], 0) is True


# ============================================================
# 档 3：段几何登记（register_kv_caches 包装）
# ============================================================

class _FakeOffloadWorker:
    """模拟 `SimpleCPUOffloadNPUWorker` 的 `register_kv_caches` 之后状态。"""

    def __init__(self):
        self.name0 = f"mock_offload_{uuid.uuid4().hex[:8]}"
        self.gpu_kv_caches = {"layer0.kv": _FakeSeg(4, 16)}
        self.cpu_kv_caches = {"layer0.kv": _FakeSeg(4, 16)}


def test_offload_segment_registration_records_geometry():
    """档3：登记后 `get_offload_segments` 应含 base/bpb/num_blocks/张量对象。"""
    from hardening.struct_registrar import _register_offload_segments
    w = _FakeOffloadWorker()
    mv.reset_violations()
    _register_offload_segments(w)
    segs = mv.get_offload_segments()
    assert set(segs) >= {"src", "dst", "src_npu", "dst_cpu"}
    s0 = segs["src"][0]
    assert s0["bpb"] == 16 and s0["num_blocks"] == 4
    assert s0["base"] == w.cpu_kv_caches["layer0.kv"].data_ptr()
    assert s0["tensor"] is w.cpu_kv_caches["layer0.kv"]      # 张量对象留存（供档2）


# ============================================================
# 端到端：p4_ops 空桩 → 真校验器（安装后）
# ============================================================

def test_offload_hook_replaces_stub():
    """`install_offload_hook()` 后 `p4_ops.cv1_batch`/`cv2_identity` 应变真校验。"""
    mv.install_offload_hook()
    assert getattr(p4_ops, "_offload_hook_installed", False) is True
    # 桩已被替换（不再是恒返 True 的 no-op）
    assert p4_ops.cv1_batch.__name__ != "cv1_batch" or \
        p4_ops.cv1_batch.__module__ == "hardening"


def test_offload_on_swap_blocks_batch_end_to_end_catches_content_error():
    """端到端：`p4_ops.on_swap_blocks_batch` 真搬现场 ⟹ 内容错必须**报**。

    ★这是"主人要的那条"：vllm 的 offload（D2H/H2D）搬错字节时，mock 是否显式失败。
    """
    mv.install_offload_hook()
    gpu = [_FakeSeg(4, 8)]
    cpu = [_FakeSeg(4, 8)]
    cpu[0].write_block(1, b"RIGHTKV\x00")
    _install_segments(gpu, cpu, 0)
    gpu[0].write_block(2, b"WRONGKV\x00")
    src = [cpu[0].data_ptr() + 1 * 8]
    dst = [gpu[0].data_ptr() + 2 * 8]
    with pytest.raises(mv.ValidationError):
        p4_ops.on_swap_blocks_batch(src, dst, [8], 0)     # ← 真调用点
    assert mv.get_violations()


# ============================================================
# ★★回归门（2026-09-24 验证代理抓到的 2 个**假阳性**，主代理亲验复现后修）
#   —— 这两个形态此前**测试完全无覆盖**（所有用例只造 1 个段），故补门。
# ============================================================

class _MultiSegBacking:
    """模拟真源码 **多段紧邻布局**（`worker.py:212-223`）。

    `seg[idx]` 起始 = `raw + idx*seg_stride_bytes`；当
    `seg_stride_bytes == num_blocks*seg_page_size_bytes`（无 padding）时，
    **段 1 的 base 恰 = 段 0 的 base + num_blocks*bpb**。
    """

    def __init__(self, n_seg: int, nb: int, bpb: int):
        self._raw = bytearray(n_seg * nb * bpb)
        self._base = id(self._raw)
        self._nb = nb
        self._bpb = bpb
        self._n = n_seg

    def seg_base(self, idx: int) -> int:
        return self._base + idx * self._nb * self._bpb

    def view(self, idx: int) -> "_MultiSegView":
        return _MultiSegView(self._raw, idx * self._nb * self._bpb,
                             self._nb, self._bpb)


class _MultiSegView:
    def __init__(self, raw, off, nb, bpb):
        self._raw, self._off, self._nb, self._bpb = raw, off, nb, bpb

    @property
    def shape(self):
        return (self._nb, self._bpb)

    def stride(self, d=0):
        return self._bpb if d == 0 else 1

    def element_size(self):
        return 1

    def data_ptr(self):
        return id(self._raw) + self._off     # ← 真形态：缓冲区基址 + 段内偏移

    def __buffer__(self, flags):
        return memoryview(self._raw)[self._off:self._off + self._nb * self._bpb]


def _register_multiseg(backing, n_seg):
    """按多段布局登记（模拟 `_register_offload_segments` 对 multi-segment 张量）"""
    def _slots():
        return [{"name": f"k{i}", "base": backing.seg_base(i),
                 "bpb": backing._bpb, "num_blocks": backing._nb,
                 "tensor": backing.view(i)} for i in range(n_seg)]
    mv.reset_violations()
    for side in ("src", "dst", "src_npu", "dst_cpu"):
        mv.record_offload_segments(side, _slots())


def test_regression_multiseg_adjacent_legal_ptr_not_flagged():
    """★回归门（Check2 假阳性）：多段**紧邻**布局下，段 N 块 0 的合法指针**必须放行**。

    初版 `_locate_offload_block`（首个整除 + 越界即 return None）会把
    段1块0（base 恰在段0网格末尾）判为越界 ⟹ 误报。修正后（遍历全段 + 最大 base）放行。
    """
    nb, bpb, n_seg = 32, 4096, 2
    bk = _MultiSegBacking(n_seg, nb, bpb)
    _register_multiseg(bk, n_seg)
    # 真源码产生的合法指针：段1 块0 / 段1 块5
    for blk in (0, 5, nb - 1):
        p = bk.seg_base(1) + blk * bpb
        assert mv.cv4_batch_addressing([p], [p], [bpb], 0) is True, \
            f"段1块{blk} 的合法指针被误报"
    assert mv.get_violations() == []


def test_regression_d2h_via_real_call_site_no_false_positive():
    """★回归门（Check3 假阳性）：D2H 经**真调用点** `on_swap_blocks_batch(...,1)`
    ⟹ 合法指针**必须不误报**。

    初版 `install_offload_hook` 把 `cv2_identity` 包成 `direction=None` ⟹ 走 H2D 槽
    用 CPU 基址表判 NPU 指针 ⟹ 误报。修正后 `cv1_batch` 记录方向、`cv2_identity` 读回。
    """
    mv.install_offload_hook()
    gpu = [_FakeSeg(4, 8)]
    cpu = [_FakeSeg(4, 8)]
    gpu[0].write_block(3, b"NPUDATA\x00")
    cpu[0].write_block(1, b"NPUDATA\x00")     # 内容一致（本门只验地址不误报）
    mv.reset_violations()
    def _slots(cs):
        return [{"name": "s", "base": t.data_ptr(), "bpb": t.stride(0) * t.element_size(),
                 "num_blocks": t.shape[0], "tensor": t} for t in cs]
    mv.record_offload_segments("src", _slots(cpu))
    mv.record_offload_segments("dst", _slots(gpu))
    mv.record_offload_segments("src_npu", _slots(gpu))
    mv.record_offload_segments("dst_cpu", _slots(cpu))
    src = [gpu[0].data_ptr() + 3 * 8]          # D2H: NPU 块3
    dst = [cpu[0].data_ptr() + 1 * 8]          # D2H: CPU 块1
    # ★真调用点，direction=1（D2H）
    p4_ops.on_swap_blocks_batch(src, dst, [8], 1)
    assert mv.get_violations() == [], f"合法 D2H 被误报: {mv.get_violations()}"


# ============================================================
# L5 判据源根治（2026-10-13）：`install_offload_exec_hook` 落盘验证
# ============================================================
#
# ★背景：L5「物理换出是否真发生」原判据源 = p4 账本（`p4_ops.on_swap_blocks_batch`
#   记账），但真部署 bootstrap 加载 C 产物 `libvllm_ascend_C.so`
#   （`csrc/torch_binding.cpp:2993` 自注册 `torch::kCPU` impl）⟹ 顶掉 mock
#   `ops.py` 的 CPU 记账 ⟹ p4 账本**恒 0** ⟹ L5 **假 NA**。
#   修法 = 包装真源码搬运链**唯一执行入口** `copy_blocks`
#   （`npu_mem_ops.py:71`），**无条件**落盘 `MOCK_OFFLOAD_LEDGER`。

def _install_fake_npu_mem_ops(monkeypatch):
    """装一个**假** `vllm_ascend.simple_kv_offload.npu_mem_ops` 模块（含 copy_blocks），
    供 hook 包装；返回 (模块, 原函数被调标记 dict)。

    ★为什么建假模块而非 import 真源码：本机无 vllm_ascend 真包（且真模块 import
    链重）；hook 的判据是"包模块命名空间的 copy_blocks"，用假模块等价验证。
    ★反证：改假模块（不返回/不落盘）⟹ 断言随变。
    """
    import sys
    import types

    calls = {"orig": 0}

    mod = types.ModuleType("vllm_ascend.simple_kv_offload.npu_mem_ops")

    def copy_blocks(src_block_ids, dst_block_ids, params):
        calls["orig"] += 1
        return ("orig-ret", len(src_block_ids))

    mod.copy_blocks = copy_blocks
    # 造包链，让 __import__("vllm_ascend.simple_kv_offload.npu_mem_ops") 成功
    for pkg_name in ("vllm_ascend", "vllm_ascend.simple_kv_offload"):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # 标记为包
            sys.modules[pkg_name] = pkg
    sys.modules[mod.__name__] = mod
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod, calls


class _Params:
    def __init__(self, direction):
        self.direction = direction


def test_exec_hook_records_ledger_on_copy_blocks(monkeypatch, tmp_path):
    """hook 装上后，调 `copy_blocks` ⟹ `MOCK_OFFLOAD_LEDGER` 落一行（含 n/direction）。"""
    import importlib
    import json as _json
    import sys

    mod, calls = _install_fake_npu_mem_ops(monkeypatch)
    # 清 hook 幂等标记，确保本次能装
    monkeypatch.delattr(mod, "_offload_exec_hook_installed", raising=False)

    led = tmp_path / "offload.jsonl"
    monkeypatch.setenv("MOCK_OFFLOAD_LEDGER", str(led))

    # 重新 import hardening 不必——直接调 hook（它按模块名 import）
    ok = mv.install_offload_exec_hook()
    assert ok is True, "hook 应成功装上（假模块已就位）"

    # 调被包装后的 copy_blocks ⟹ 应落盘 + 转调原函数
    ret = mod.copy_blocks([1, 2, 3], [4, 5, 6], _Params(direction=1))
    assert ret == ("orig-ret", 3), "包装必须转调原函数（返回值不变）"
    assert calls["orig"] == 1, "原函数必须被调一次"

    lines = led.read_text().strip().splitlines()
    assert len(lines) == 1, f"应落 1 行，实得 {len(lines)}"
    rec = _json.loads(lines[0])
    assert rec["op"] == "copy_blocks"
    assert rec["n"] == 3
    assert rec["direction"] == 1
    assert "pid" in rec


def test_exec_hook_no_ledger_env_no_write(monkeypatch, tmp_path):
    """未设 `MOCK_OFFLOAD_LEDGER` ⟹ 不落盘，但**仍转调原函数**（零行为变化）。"""
    mod, calls = _install_fake_npu_mem_ops(monkeypatch)
    monkeypatch.delattr(mod, "_offload_exec_hook_installed", raising=False)
    monkeypatch.delenv("MOCK_OFFLOAD_LEDGER", raising=False)

    ok = mv.install_offload_exec_hook()
    assert ok is True

    ret = mod.copy_blocks([1], [2], _Params(direction=0))
    assert ret == ("orig-ret", 1)
    assert calls["orig"] == 1


def test_exec_hook_counterproof_orig_not_called_when_wrapped_wrong(monkeypatch, tmp_path):
    """★反证（有区分度）：若 hook **没**包装到该模块的 copy_blocks（模拟漏包），
    则 ledger **空** ⟹ 证明本测试真的在检验"包装是否生效"。

    手段：装假模块后**不**调 hook，直接调 copy_blocks ⟹ ledger 必空。
    """
    mod, calls = _install_fake_npu_mem_ops(monkeypatch)
    led = tmp_path / "offload.jsonl"
    monkeypatch.setenv("MOCK_OFFLOAD_LEDGER", str(led))
    # ★故意**不**调 install_offload_exec_hook

    ret = mod.copy_blocks([1, 2], [3, 4], _Params(direction=1))
    assert ret == ("orig-ret", 2)
    assert not led.exists() or led.read_text().strip() == "", \
        "未装 hook 时不应有任何落盘（否则本测试无区分度）"
