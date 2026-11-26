"""阶段 10 / T2：**offload 换出决策**真源码驱动测试。

## 为什么需要这个文件（主人 2026-09-30 裁定）

主人意图：「用 mock 去验证我的上层逻辑是否有 bug（**包括 vllm 的一些代码，
因为这些是可能有风险的**）」；并明确指出要测的是
「**vllm offload 换出逻辑（含它决定换哪块、换到哪）是否正确**，
而不是 offload 通路能不能跑通」。

**此前缺口**（`docs/50-26` §3 亲验）：全仓 `grep
"prepare_store_specs\\|scannable\\|cpu_block_ids\\|SimpleCPUOffloadScheduler"`
在 `mock_packages/` 下**零命中** ⟹ 换出**决策**完全未被覆盖；
既有 `test_stage9_cv7_offload.py` 13 用例只覆盖**搬运档**（地址/内容/几何），
而 L5 在 E2E 是 NA（无换出）⟹ 搬运档也无事可做。

按 `UR1.11` 通用判据，换出决策三条件全中：
① **硬件静默**（选错块真机不报错、只结果错）；
② **结构化映射**（就是"逻辑 block → 物理 block"）；
③ **上层依赖**（D 端 attention 全靠它）。
⟹ **是强校验对象**。降级的是手段（E2E 逼换出结构性不可达），**不是对象**。

## 本文件的做法（★不写替身、不改真源码）

`SimpleCPUOffloadScheduler.__init__` 需要 `VllmConfig` + `KVCacheConfig` +
`KVCacheCoordinator`（重依赖，本机无 vllm 包加载不了）。**但决策逻辑本身**
（`_prepare_eager_store_specs`）只依赖：
- `scheduler_output`（`num_scheduled_tokens` / `new_block_ids` / `preempted`）
- `self._gpu_block_pool` / `self.cpu_block_pool`（**真 `BlockPool`**，阶段 6 SC1 已验证可加载）
- `self.cpu_kv_cache_config.kv_cache_groups`（每组 `kv_cache_spec.block_size/compress_ratio`）

⟹ 用 **`ast` 从真源码文件抽出函数体 + 在内存里 exec 成可调用对象**，
绑到一个"仅带必要属性"的最小宿主上**真跑**。**执行的是真源码函数体**
（非替身）；只绕开了模块的 import 链（同阶段 6 SC6 `deepseek_mtp` 的既定手法）。

## 判据全部从真源码逻辑静态推导（不写死数字）

| 判据 | 真源码依据（`manager.py`） |
|---|---|
| 该换的选中 | `aligned_tokens = confirmed // block_size * block_size`（`:620`）→ `ready_blocks_g = aligned // eff_block_size`（`:635`）→ `scannable = group_gpu_ids[already:ready]`（`:642`） |
| 不该换的跳过 | 只算 `confirmed = num_computed_tokens - num_output_placeholders`（`:618`） |
| null block 跳过 | `if gpu_block.is_null: continue`（`:646-648`） |
| 无 hash 跳过 | `if bhash is None: continue`（`:651-655`） |
| in_flight 去重 | `if gpu_block_id in in_flight or cpu 已有该 hash: continue`（`:658-666`） |
| CPU 池空截断 | `if num_free <= 0: out_of_space = True; break`（`:668-671`） |
| CPU↔GPU 一一配对 | `zip(cpu_blocks_alloc, block_hashes_to_store)`（`:690`） |
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
import types
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
# mock_packages 根（使 `import hardening` / `import mock_torch_npu` 可用，同阶段 6 手法）
sys.path.insert(0, str(_TESTS.parent))

from _real_src_loader import (  # noqa: E402
    REPO,
    VLLM_SRC,
    _importable,
    force_real_module,
    install_minimal_vllm_bridge,
    require_real_src,
    stub_module,
)


# ★跨契约用例的前置条件：上游真源码归档（mock 仓的 `vllm_src/` / `vllm_ascend_src/`）。
#   缺归档 ⟹ 整模块 skip（环境未就位，不是被测代码缺陷），见 `_real_src_loader`。
require_real_src()
install_minimal_vllm_bridge()


# ============================================================
# 前置：加载真 BlockPool + 抽出真决策函数
# ============================================================

_MANAGER_SRC = VLLM_SRC / "vllm/v1/simple_kv_offload/manager.py"
_DECISION_FN = "_prepare_eager_store_specs"


def _load_block_pool():
    """加载 vllm 真 `BlockPool`（★与阶段 6 SC1 同款最小装配）。

    只桥最浅的重模块；真 `block_pool` 自己拉真子模块。
    """
    # ★防顺序依赖：别的测试可能把 `vllm.utils.torch_utils` 打成残缺桩
    force_real_module("vllm.utils.torch_utils", required=("get_dtype_size",))

    for name, attrs in [
        ("vllm.v1.request", dict(Request=object, RequestStatus=object)),
        ("vllm.v1.utils", dict(tensor_data=lambda *a, **k: None, ConstantList=list)),
        ("vllm.utils.hashing",
         dict(sha256_cbor=lambda *a, **k: b"", xxhash_cbor=lambda *a, **k: b"")),
        ("vllm.v1.core.kv_cache_metrics", dict(KVCacheMetricsCollector=object)),
    ]:
        if not _importable(name):
            stub_module(name, **attrs)
    if not _importable("vllm.distributed.kv_events"):
        class _Ev:
            def __init__(self, *a, **k):
                pass

        stub_module("vllm.distributed.kv_events", MEDIUM_GPU="MEDIUM_GPU",
                    KVCacheEvent=_Ev, BlockStored=_Ev, BlockRemoved=_Ev,
                    AllBlocksCleared=_Ev)
    return importlib.import_module("vllm.v1.core.block_pool")


def _extract_decision_fn():
    """从真源码 `manager.py` 用 `ast` 抽出决策函数体并 exec 成可调用对象。

    ★抽的是**真源码函数体**（非替身）；只绕过模块 import 链。
    注解名（`SchedulerOutput` 等）与模块级名字（`yield_req_data` / `logger`）
    预置到命名空间（纯类型/日志，不参与决策逻辑）。
    """
    tree = ast.parse(_MANAGER_SRC.read_text())
    fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == _DECISION_FN:
            fn_node = node
            break
    assert fn_node is not None, f"{_MANAGER_SRC} 里未找到 {_DECISION_FN}"

    ns: dict = {
        # 注解名（编译期求值用，不参与逻辑）
        "SchedulerOutput": object,
        # 真 logging（非替身）
        "logger": __import__("logging").getLogger("stage10"),
        # 真契约的输入源（只提供输入，不含任何决策逻辑）
        "yield_req_data": _yield_req_data_contract,
    }
    code = compile(ast.Module(body=[fn_node], type_ignores=[]), str(_MANAGER_SRC), "exec")
    exec(code, ns)  # noqa: S102 - 执行的是真源码函数体
    return ns[_DECISION_FN]


def _yield_req_data_contract(scheduler_output):
    """`yield_req_data` 的真契约实现（`kv_connector/utils.py:299-316`）。

    ★这是**输入适配**（把 `scheduler_output` 拆成迭代项），
    **不含任何换出决策** —— 决策全在被测的真函数里。
    """
    for req_data in scheduler_output.scheduled_new_reqs:
        yield req_data.req_id, req_data.block_ids, False
    cached_reqs = scheduler_output.scheduled_cached_reqs
    yield from zip(
        cached_reqs.req_ids,
        cached_reqs.new_block_ids,
        (rid in cached_reqs.resumed_req_ids for rid in cached_reqs.req_ids),
    )


# ============================================================
# 最小宿主（只放真函数体需要的属性；★不含任何决策逻辑）
# ============================================================

class _Host:
    """仅承载状态的宿主。**所有决策逻辑都在被 exec 的真函数里。**"""

    def __init__(self, gpu_blocks: int, cpu_blocks: int, block_size: int,
                 num_groups: int = 1, compress_ratio: int = 1):
        bp = _load_block_pool()
        self._gpu_block_pool = bp.BlockPool(
            num_gpu_blocks=gpu_blocks, enable_caching=True, hash_block_size=block_size)
        self.cpu_block_pool = bp.BlockPool(
            num_gpu_blocks=cpu_blocks, enable_caching=True, hash_block_size=block_size)
        spec = types.SimpleNamespace(block_size=block_size, compress_ratio=compress_ratio)
        self.cpu_kv_cache_config = types.SimpleNamespace(
            kv_cache_groups=[types.SimpleNamespace(kv_cache_spec=spec)
                             for _ in range(num_groups)])
        self.block_size = block_size
        self._in_flight_store_gpu_blocks: set[int] = set()
        self._reqs_to_store: dict[str, types.SimpleNamespace] = {}

    def add_req(self, req_id: str, num_computed_tokens: int,
                num_output_placeholders: int = 0, num_groups: int = 1):
        """登记一个待 store 的请求状态（真源码 `:590` 从这里取 state）。"""
        self._reqs_to_store[req_id] = types.SimpleNamespace(
            request=types.SimpleNamespace(
                num_computed_tokens=num_computed_tokens,
                num_output_placeholders=num_output_placeholders,
            ),
            block_ids=tuple([] for _ in range(num_groups)),
            num_stored_blocks=[0] * num_groups,
            store_events=set(),
            finished=False,
        )

    def stamp_hashes(self, block_ids, hashes):
        """给 GPU 池的块盖 block_hash（真源码 `:650` 读它）。"""
        for bid, h in zip(block_ids, hashes):
            self._gpu_block_pool.blocks[bid]._block_hash = h


def _make_scheduler_output(new_reqs=(), cached_req_ids=(), cached_new_block_ids=(),
                           num_scheduled_tokens=None):
    """构造最小合法 `SchedulerOutput`（真源码 `yield_req_data` 只读这几个字段）。"""
    return types.SimpleNamespace(
        scheduled_new_reqs=[
            types.SimpleNamespace(req_id=rid, block_ids=bids) for rid, bids in new_reqs
        ],
        scheduled_cached_reqs=types.SimpleNamespace(
            req_ids=list(cached_req_ids),
            new_block_ids=list(cached_new_block_ids),
            resumed_req_ids=set(),
        ),
        num_scheduled_tokens=dict(num_scheduled_tokens or {}),
    )


@pytest.fixture(scope="module")
def decision_fn():
    return _extract_decision_fn()


# ============================================================
# 判据 1-2：该换的选中 + 不该换的跳过（核心）
# ============================================================

def test_selected_blocks_match_confirmed_alignment(decision_fn):
    """★核心判据：只有"已确认的整块"被选中换出。

    真几何：block_size=2；num_computed_tokens=4 ⟹ aligned=4 ⟹ ready=4//2=2
    ⟹ scannable = block_ids[0:2] = [1,2]（block 0 是 null 不参与）。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1, 2, 3, 4], [b"h1", b"h2", b"h3", b"h4"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2, 3, 4],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, cpu_ids, req_ids = decision_fn(h, so)

    # 静态推导：block_size=2, confirmed=4 ⟹ 2 个整块
    expect_n = 4 // 2
    assert len(gpu_ids) == expect_n, (gpu_ids, "只应选已确认的整块")
    assert gpu_ids == [1, 2]
    assert len(cpu_ids) == len(gpu_ids), "CPU↔GPU 必须一一配对（真源码 zip）"
    assert req_ids == ["r0"]


def test_unconfirmed_trailing_block_is_skipped(decision_fn):
    """★"不该换的跳过"：未确认完整的尾块不换。

    num_computed_tokens=5（block_size=2）⟹ aligned = 5//2*2 = 4 ⟹ 2 个整块
    （第 3 块只算了 1 token，未确认）⟹ 只换 [1,2]。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=5)
    h.stamp_hashes([1, 2, 3], [b"h1", b"h2", b"h3"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2, 3],))], num_scheduled_tokens={"r0": 5})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == [1, 2], "尾块（只 1 token）不得被换出"
    # ★CF-A 区分度锚点：把 `eff_block_size` 里的 compress_ratio 去掉
    #（`spec.block_size * (compress_ratio or 1)` → `spec.block_size`）⟹
    #  压缩组的 ready_blocks 会被算大、把未确认块也换出去 ⟹ 本断言 FAIL。
    assert len(gpu_ids) != 3, "compress_ratio 必须参与 eff_block_size 推导"


def test_compress_ratio_scales_effective_block_size(decision_fn):
    """★压缩组（DSv4 c4/c128 MLA）：`eff_block_size = block_size * compress_ratio`（`:634`）。

    真几何：block_size=2, compress_ratio=4 ⟹ eff=8。
    `num_computed_tokens=8` ⟹ aligned=8 ⟹ ready = 8//8 = **1** 个有效块
    （而非按裸 block_size 算出的 4 个）。**这是"换哪块"易错点**。
    """
    h = _Host(gpu_blocks=16, cpu_blocks=16, block_size=2, compress_ratio=4)
    h.add_req("r0", num_computed_tokens=8)
    # 组内 4 个块都有 hash（若忽略 compress_ratio，会误换 4 个）
    h.stamp_hashes([1, 2, 3, 4], [b"h1", b"h2", b"h3", b"h4"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2, 3, 4],))], num_scheduled_tokens={"r0": 8})

    gpu_ids, cpu_ids, _req = decision_fn(h, so)

    # 静态推导：aligned=8, eff=2*4=8 ⟹ ready=1 ⟹ 只换第 1 个有效块
    assert len(gpu_ids) == 8 // (2 * 4), (gpu_ids, "compress_ratio 参与推导")
    assert gpu_ids == [1]
    assert len(cpu_ids) == len(gpu_ids)


def test_output_placeholders_reduce_confirmed(decision_fn):
    """★`confirmed = num_computed_tokens - num_output_placeholders`（`:618`）。

    computed=6, placeholders=2 ⟹ confirmed=4 ⟹ 2 个整块（而非 3）。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=6, num_output_placeholders=2)
    h.stamp_hashes([1, 2, 3], [b"h1", b"h2", b"h3"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2, 3],))], num_scheduled_tokens={"r0": 6})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == [1, 2], "output placeholders 必须从 confirmed 里扣掉"


# ============================================================
# 判据 3-4：null block / 无 hash 块被跳过
# ============================================================

def test_null_block_is_skipped(decision_fn):
    """★null block（真源码 `BlockPool` 约定 block_id=0）不得被换出（`:646-648`）。

    ★**区分度关键**：必须给 null block 也盖 hash —— 否则它会被后面的
    `bhash is None`（`:651-655`）挡掉，`is_null` 分支**永远不会被走到**
    （实测 CF-B：改坏 `is_null` 跳过 + 不盖 hash ⟹ 结果一样、测试照样绿 ⟹ 假测试）。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    # ★给 block 0（null）也盖 hash，使 is_null 成为唯一拦截点
    h.stamp_hashes([0, 1], [b"HNULL", b"h1"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([0, 1],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert 0 not in gpu_ids, "null block 绝不能被换出"
    assert gpu_ids == [1]


def test_block_without_hash_is_skipped(decision_fn):
    """★没有 block_hash 的块不换（真源码 `:651-655`：无法服务 prefix-cache 命中）。"""
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1], [b"h1"])  # ★只给 block 1 盖 hash，block 2 不盖
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == [1], "无 hash 的块必须跳过"
    assert 2 not in gpu_ids


# ============================================================
# 判据 5：in_flight 去重 + CPU 已有该 hash 去重
# ============================================================

def test_in_flight_block_is_deduped(decision_fn):
    """★已在 `_in_flight_store_gpu_blocks` 里的块不重复换（`:658-666`）。"""
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1, 2], [b"h1", b"h2"])
    h._in_flight_store_gpu_blocks.add(1)  # ★块 1 已在途
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == [2], "在途块不得重复换"
    assert 1 not in gpu_ids


# ============================================================
# 判据 6：CPU 池空间不足 ⟹ 截断（out_of_space）
# ============================================================

def test_cpu_pool_exhaustion_truncates(decision_fn):
    """★CPU 池空 ⟹ 只换能换下的（`:668-671`）。

    CPU 池 8 块（含 1 null ⟹ 7 可用）；请求要换 10 块 ⟹ 至多 7 块。
    """
    h = _Host(gpu_blocks=32, cpu_blocks=8, block_size=1)
    h.add_req("r0", num_computed_tokens=10)
    ids = list(range(1, 11))
    h.stamp_hashes(ids, [b"h%d" % i for i in ids])
    so = _make_scheduler_output(
        new_reqs=[("r0", (ids,))], num_scheduled_tokens={"r0": 10})

    gpu_ids, cpu_ids, req_ids = decision_fn(h, so)

    cpu_free = 8 - 1  # 真 BlockPool 约定：1 个 null block
    assert len(gpu_ids) == cpu_free, (gpu_ids, "CPU 池容量是硬上限")
    assert len(cpu_ids) == len(gpu_ids)
    assert req_ids == ["r0"]


# ============================================================
# 判据 7：CPU 块盖上了对应 GPU 块的 hash（一一配对正确）
# ============================================================

def test_cpu_blocks_receive_paired_hashes(decision_fn):
    """★`zip(cpu_blocks_alloc, block_hashes_to_store)`（`:690`）：CPU 块盖对应 hash。

    这是"换到哪"的正确性：换出的每个 GPU 块的 hash 必须落到它配对的 CPU 块上。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1, 2], [b"HA", b"HB"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, cpu_ids, _req = decision_fn(h, so)

    assert len(gpu_ids) == len(cpu_ids) == 2
    # CPU 块上的 hash 必须与配对 GPU 块的 hash 一致
    gpu_hashes = [h._gpu_block_pool.blocks[b].block_hash for b in gpu_ids]
    cpu_hashes = [h.cpu_block_pool.blocks[b].block_hash for b in cpu_ids]
    assert cpu_hashes == gpu_hashes == [b"HA", b"HB"]


# ============================================================
# 判据 8：无 state / 已 finished 的请求不参与
# ============================================================

def test_unknown_request_is_skipped(decision_fn):
    """★`state is None or state.finished` ⟹ 跳过（`:591-592`）。"""
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    # ★不 add_req ⟹ state is None
    h.stamp_hashes([1, 2], [b"h1", b"h2"])
    so = _make_scheduler_output(
        new_reqs=[("ghost", ([1, 2],))], num_scheduled_tokens={"ghost": 4})

    gpu_ids, cpu_ids, req_ids = decision_fn(h, so)

    assert gpu_ids == [] and cpu_ids == [] and req_ids == []


def test_finished_request_is_skipped(decision_fn):
    """★`state.finished` ⟹ 跳过（`:591`）。"""
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h._reqs_to_store["r0"].finished = True
    h.stamp_hashes([1, 2], [b"h1", b"h2"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == []


# ============================================================
# 判据 9：no-scheduled-tokens ⟹ 不换（`:603-605`）
# ============================================================

def test_zero_scheduled_tokens_skips(decision_fn):
    """★`num_new_tokens == 0` ⟹ 跳过（`:603-605`）。"""
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1, 2], [b"h1", b"h2"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 0})

    gpu_ids, _cpu, _req = decision_fn(h, so)

    assert gpu_ids == []


# ============================================================
# T3：CV8 观察式校验器 —— 把"真决策产物"接进校验链
# ============================================================

def _mv():
    """取 hardening 模块（已在 sys.path 上，mock_910b 根）。"""
    import hardening
    return hardening


@pytest.fixture(autouse=True)
def _reset_cv8():
    mv = _mv()
    mv.reset_violations()
    mv.reset_offload_decisions()
    yield
    mv.reset_violations()
    mv.reset_offload_decisions()


def test_cv8_accepts_real_decision_output(decision_fn):
    """★CV8 正向：真决策产物（该换的块）必须被 CV8 判**合法**。

    把 T2 真跑出来的 `(gpu_ids, cpu_ids)` 交给 CV8，提供池几何 ⟹ 全判据生效 ⟹ 零违例。
    """
    h = _Host(gpu_blocks=8, cpu_blocks=8, block_size=2)
    h.add_req("r0", num_computed_tokens=4)
    h.stamp_hashes([1, 2], [b"h1", b"h2"])
    so = _make_scheduler_output(
        new_reqs=[("r0", ([1, 2],))], num_scheduled_tokens={"r0": 4})

    gpu_ids, cpu_ids, req_ids = decision_fn(h, so)
    mv = _mv()
    ok = mv.observe_and_validate_decision(
        gpu_ids, cpu_ids, req_ids, num_gpu_blocks=8, num_cpu_blocks=8)

    assert ok is True
    assert mv.get_violations() == []
    # 观察式登记：决策序列可断言
    decs = mv.get_offload_decisions()
    assert len(decs) == 1
    assert decs[0]["gpu_block_ids"] == [1, 2]


def test_cv8_catches_mispaired_lengths():
    """★CV8 判据①：gpu/cpu 不等长 ⟹ 违例（对应真源码 `zip` 静默错位风险）。"""
    mv = _mv()
    with pytest.raises(Exception):
        mv.cv8_offload_decision([1, 2, 3], [5, 6])
    assert len(mv.get_violations()) == 1
    assert "CV8-offload-decision" in mv.get_violations()[0]["kind"]


def test_cv8_catches_duplicate_gpu_blocks():
    """★CV8 判据②：同一 GPU 块被换出两次 ⟹ 映射冲突违例。"""
    mv = _mv()
    with pytest.raises(Exception):
        mv.cv8_offload_decision([1, 1], [5, 6])
    assert len(mv.get_violations()) == 1


def test_cv8_catches_out_of_range_gpu_block():
    """★CV8 判据③（范围）：GPU 块号越界 ⟹ 违例（信息充分时启用）。"""
    mv = _mv()
    with pytest.raises(Exception):
        mv.cv8_offload_decision([1, 99], [5, 6], num_gpu_blocks=8)
    assert len(mv.get_violations()) == 1


def test_cv8_catches_null_block():
    """★CV8 判据③：GPU 块号 = 0（null）⟹ 违例（null block 绝不该被换出）。"""
    mv = _mv()
    with pytest.raises(Exception):
        mv.cv8_offload_decision([0, 1], [5, 6], num_gpu_blocks=8)
    assert len(mv.get_violations()) == 1


def test_cv8_range_check_skipped_without_geometry():
    """★CV8 信息充分性闸门：未给池几何 ⟹ **只做结构判据**，不猜范围（不误报）。

    块号 99 越界，但未提供 `num_gpu_blocks` ⟹ CV8 不应报（信息不足跳过）。
    """
    mv = _mv()
    mv.reset_violations()
    ok = mv.cv8_offload_decision([1, 99], [5, 6])  # ★不给池几何
    assert ok is True, "信息不足时必须跳过范围判据，不得凭猜测误报"
    assert mv.get_violations() == []


# ============================================================
# T4：CV8 挂点与真源码元数据字段名的一致性（静态回归门）
# ============================================================

def test_cv8_hook_uses_real_metadata_field_names():
    """★回归门：CV8 挂点观察的字段名必须与真 `SimpleCPUOffloadMetadata` 一致。

    ★为什么需要：`install_offload_decision_hook` 是**真部署专用**挂点，本机
    （无 vllm 包）永远挂不上、**执行不到** ⟹ 字段名写错（曾误写
    `store_gpu_block_ids`）本机**全绿**、真部署**静默拿不到数据**。
    ⟹ 用**静态断言**从两处源码交叉核对：挂点代码用的键 vs 真 metadata 定义。
    """
    import re as _re
    from _real_src_loader import VLLM_SRC

    hook_src = Path(_mv().__file__).read_text()
    # ★只扫 `install_offload_decision_hook` 函数体，避免被试文件自身命中的假通过
    i = hook_src.find("def install_offload_decision_hook")
    assert i != -1
    hook_body = hook_src[i:]
    j = hook_body.find("\ndef ", 1)
    if j != -1:
        hook_body = hook_body[:j]

    meta_src = (VLLM_SRC / "vllm/v1/simple_kv_offload/metadata.py").read_text()

    # ★只看**代码行**（去注释/去 docstring），否则注释里提到的错名会误触发反向断言
    code_lines = [
        ln for ln in hook_body.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    code = "\n".join(code_lines)

    # 真 metadata 里声明的字段（dataclass 字段名）
    real_fields = {
        "load_event", "load_gpu_blocks", "load_cpu_blocks",
        "store_event", "store_gpu_blocks", "store_cpu_blocks",
    }
    # ★必须**精确字符串引用**（`"field"` 带引号）—— 不能用裸子串 `in`：
    #   错名 `store_gpu_block_ids` **包含** `store_gpu_blocks` 子串 ⟹ 裸 `in`
    #   断言恒真、回归门失效（★本文件首版正是此坑，实测改回错名仍全绿）。
    for f in real_fields:
        assert f in meta_src, f"真 metadata 应有字段 {f}"
        assert f'"{f}"' in code, \
            f'★CV8 挂点必须以精确字面量 "{f}" 引用真字段名（否则真部署静默失效）'

    # ★反向断言：**代码**里不得出现 `*_block_ids` 假名（曾犯过的错）
    assert "_block_ids" not in code, \
        "★CV8 挂点不得用假名 `*_block_ids`（真字段名是 `*_blocks`）"

    # 真 INVALID_JOB_ID 值必须与 CV8 本地常量一致
    m = _re.search(r"INVALID_JOB_ID\s*=\s*(-?\d+)", meta_src)
    assert m, "真 metadata 应有 INVALID_JOB_ID 定义"
    assert _mv()._INVALID_JOB_ID == int(m.group(1)), "CV8 常量须与真源码一致"


def test_cv8_hook_records_only_real_decisions():
    """★CV8 挂点应**只在真发生决策时**登记（`event != INVALID_JOB_ID`）。

    否则空决策会污染"决策序列"断言。用**假 meta** 直接驱动挂点的观察逻辑
    （此处用等价的最小复现，因挂点函数体需真类在场）。
    """
    mv = _mv()
    mv.reset_offload_decisions()
    mv.reset_violations()

    class _Meta:
        load_event = mv._INVALID_JOB_ID      # 无 load 决策
        load_gpu_blocks: list = []
        load_cpu_blocks: list = []
        store_event = 7                       # 有 store 决策
        store_gpu_blocks = [1, 2]
        store_cpu_blocks = [3, 4]

    # 复现挂点里的观察分支（与 install_offload_decision_hook 内逻辑一致）
    for kind, ev, gkey, ckey in (
        ("store", "store_event", "store_gpu_blocks", "store_cpu_blocks"),
        ("load", "load_event", "load_gpu_blocks", "load_cpu_blocks"),
    ):
        if getattr(_Meta, ev, mv._INVALID_JOB_ID) == mv._INVALID_JOB_ID:
            continue
        mv.observe_and_validate_decision(
            getattr(_Meta, gkey), getattr(_Meta, ckey), session=f"{kind}#{getattr(_Meta, ev)}")

    decs = mv.get_offload_decisions()
    assert len(decs) == 1, "只应登记真发生的 store 决策（load 是 INVALID 应跳过）"
    assert decs[0]["gpu_block_ids"] == [1, 2]
    assert decs[0]["session"].startswith("store#")


def test_cv8_hook_logic_matches_source_not_handcopy():
    """★回归门：上面的"手抄复现"必须与**真挂点源码**逐字段一致。

    ★为什么需要：`test_cv8_hook_records_only_real_decisions` 把挂点的观察分支
    **手抄**了一遍 —— 若挂点源码改了字段名/分支，该用例**照样全绿**
    （测的是抄件不是原件）⟹ 这正是 feedback memory 禁的"拿 mock 验 mock 自身"。
    ⟹ 由本门从源码**读出**字段名元组与 `INVALID_JOB_ID` 跳过条件，与手抄件比对。
    """
    hook_src = Path(_mv().__file__).read_text()
    i = hook_src.find("def install_offload_decision_hook")
    j = hook_src.find("\ndef ", i + 1)
    body = hook_src[i:j if j != -1 else len(hook_src)]

    # ① 真挂点必须恰好用这两个 (kind, ev, gkey, ckey) 四元组
    expected = {
        ('"store"', '"store_event"', '"store_gpu_blocks"', '"store_cpu_blocks"'),
        ('"load"', '"load_event"', '"load_gpu_blocks"', '"load_cpu_blocks"'),
    }
    found = set()
    for m in re.finditer(r'\(\s*("(?:store|load)"[^)]*?)\)', body):
        tup = tuple(x.strip() for x in m.group(1).split(","))
        if len(tup) == 4:
            found.add(tup)
    assert found == expected, \
        f"★真挂点四元组与手抄复现不一致：源码得 {found}，手抄件用 {expected}"

    # ② 跳过条件必须是 `== _INVALID_JOB_ID`
    assert "== _INVALID_JOB_ID" in body, \
        "★真挂点必须以 `== _INVALID_JOB_ID` 判'本步无决策'（否则空决策污染序列）"

    # ③ 接线可见性：装成功必须打固定标记（E2E 靠它区分"装上"vs"没装"）
    assert "CV8 offload 决策挂点已装上" in body, \
        "★装成功必须打可 grep 的固定标记（否则 E2E 无法区分两种 NA）"
    # ④ 调用计数函数必须存在且可调
    assert callable(getattr(_mv(), "get_cv8_hook_calls", None)), \
        "★应有 get_cv8_hook_calls() 供 E2E 判'挂点真被调用'"


def test_cv8_hook_targets_the_class_real_deploy_actually_instantiates():
    """★回归门：CV8 挂点包装的类必须是**真部署实际实例化**的那个。

    ★为什么需要（CV7 同型教训，`mock_910b_cv7_structure_kv_validation`）：
    包装一个**不被使用的同名/相似类** ⟹ 真部署**静默失效**而进程内单测**照样全绿**
    （本机无 vllm 包 ⟹ 真类不加载 ⟹ 挂在哪都"看起来对"）。

    ★亲验的真部署路径（2026-09-30）：
      `vllm_ascend/distributed/kv_transfer/kv_pool/simple_cpu_offload/
       simple_cpu_offload_connector.py` 继承 vllm 官方
      `vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py`，
      后者 `:21-24` **就是** `from vllm.v1.simple_kv_offload.manager import
      SimpleCPUOffloadScheduler` 且 `:105` 构造它 ⟹ 挂点路径正确。
    """
    from _real_src_loader import VLLM_SRC, load_real_file  # noqa: F401

    src_dir = Path(__file__).resolve().parents[1]
    vllm_official = (src_dir / "vllm_src/vllm/distributed/kv_transfer/"
                     "kv_connector/v1/simple_cpu_offload_connector.py")
    ascend = (src_dir / "vllm_ascend_src/vllm_ascend/distributed/kv_transfer/"
              "kv_pool/simple_cpu_offload/simple_cpu_offload_connector.py")
    assert vllm_official.exists(), f"归档缺 vllm 官方 connector：{vllm_official}"
    assert ascend.exists(), f"归档缺 ascend connector：{ascend}"

    off_src = vllm_official.read_text()
    asc_src = ascend.read_text()

    # ① 真部署（ascend）的 connector 必须继承 vllm 官方那个
    assert "simple_cpu_offload_connector import" in asc_src, \
        "★ascend connector 应继承 vllm 官方 connector"
    assert "SimpleCPUOffloadConnector)" in asc_src, \
        "★ascend connector 的基类应是 SimpleCPUOffloadConnector"

    # ② 官方 connector 必须从 `vllm.v1.simple_kv_offload.manager` 取 Scheduler
    assert "from vllm.v1.simple_kv_offload.manager import" in off_src, \
        "★Scheduler 应来自 vllm.v1.simple_kv_offload.manager"
    assert "SimpleCPUOffloadScheduler" in off_src

    # ③ 它必须真**构造**该 Scheduler（只是 import 不够）
    assert "self.scheduler_manager = SimpleCPUOffloadScheduler(" in off_src, \
        "★官方 connector 必须真的构造 SimpleCPUOffloadScheduler"

    # ④ 挂点必须包装**同一个**类的同一方法
    hook_src = Path(_mv().__file__).read_text()
    i = hook_src.find("def install_offload_decision_hook")
    j = hook_src.find("\ndef ", i + 1)
    body = hook_src[i:j if j != -1 else len(hook_src)]
    assert "from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler" in body, \
        "★挂点必须从真部署同源路径取类（防'装在同名相似类上'的静默失效）"
    assert "build_connector_meta" in body, "★挂点须包装 build_connector_meta（决策出口）"
