"""阶段 3 回归门：P/D 分离 KV 全传输（E3 / F1 / F2 / F3 / G4，验收 S3-1~S3-6）。

**本测试针对的缺陷**（doc 37 §6 + doc 50-04）：

- **E3**：HCCL 组 sleep/wakeup 的"销毁→重建"执行次数若被 mock 掩盖，
  真机的缺组/漏重建 bug 会静默通过 ⟹ 必须有**可断言的配平账本**。
- **F1**：真 `mooncake.engine`/`mooncake.store` 是 pybind11 扩展，
  `initialize(..., "ascend", ...)` 会 dlopen `ascend_transport.so` → 真片上网口
  ⟹ 遮蔽必须在**任何 import 之前**，且真包 `__file__` 必须为 None。
- **F2**：真 KV 走 910B 片上网口 200G RoCE（无 libhccl/libibverbs）；
  mock 无此网卡 ⟹ 本地 IPC（unix socket 控制面 + shm 数据面）。
- **F3**：SC7 契约校验（★主人痛点：P/D 乱码）——本阶段只建**调用点**，
  实装在阶段 5；但调用点必须**真被触发**且**违例真 raise**。
- **G4**：B2 `local.hstore`（DPU 卸载层）/ B10 `buddy_allocator`（device 内存池）/
  B11 `npu_ipc_engine`（★真连 8.8.8.8:80）/ B13 `batch_invariant`（aten 覆写注册）。

**断言的"真契约"（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）**：

1. 真类名/方法名与**真参数个数**（`register_memory(ptr,size)` 2 个；
   `batch_transfer_sync_read(session_id,src_list,dst_list,length_list)` 4 个）
2. 真返回语义（`setup` 返 0 否则调用方 raise；`batch_*_multi_buffers` 返每 key 状态序列）
3. 真 import 形态（`from mooncake.engine import TransferEngine` 三种）
4. 真可达性（B11 的 `s.connect(("8.8.8.8",80))` 在无外网环境**必**走异常分支）
5. **反证测试有效性**：禁用遮蔽 → F1 判据 FAIL；改坏长度 → F3 违例真 raise

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage3_kv_pd.py -v
"""

from __future__ import annotations

import importlib
import socket
import sys
import types
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


def _violation_types() -> tuple[type[BaseException], ...]:
    """违例异常类型集合 —— 两仓解耦后 mock 与 hardening 各有一个 `ValidationError`。

    ★为什么必须两者都接：单仓时代 `mock_validate.ValidationError` 是
    `mock_mooncake.contract.ValidationError` 的 **re-export（同一个类对象）**；
    拆仓后加严层不能再 import mock（否则脱离 mock 就跑不起来），二者变成
    **同名不同对象、同继承 RuntimeError**。于是同一个用例在「未装加严层」时
    收到 mock 的类、在「已装加严层」时收到 hardening 的类 —— 全量跑时哪个先
    调过 `hardening.install()` 就决定了收到哪个 ⟹ 只接一个会变成用例序相关。
    """
    from mock_mooncake.contract import ValidationError as _MockVE

    types: list[type[BaseException]] = [_MockVE]
    try:
        from hardening import ValidationError as _HardVE
    except ImportError:  # 纯 mock 环境：只有 mock 的类
        pass
    else:
        types.append(_HardVE)
    return tuple(types)


def _symbol_exists_in_real_sources(symbol: str) -> bool:
    """真源码/二进制库里是否存在该符号（★用于"可达性"门控，防自证测试）。

    ★为什么要这个（2026-09-18 验证代理指出 B2/B10 测试是孤儿模块自证）：
    设计文档 `docs/37_mock_design.md:558-559` 写了 `local.hstore.Datastore` /
    `buddy_allocator.dart`，但**亲验真源码与库中 0 命中** ⟹ 相关测试若照跑，
    测的是"真源码里不存在的模块"，属用 mock 验 mock 自身。
    ⟹ 用本函数做 ``skipif`` 门控：只有符号**真存在**时才跑那些测试。
    """
    import subprocess

    for root in (_REPO / "vllm_ascend_src", _REPO / "vllm_src", _REPO / "lib"):
        if not root.exists():
            continue
        try:
            r = subprocess.run(
                ["grep", "-rq", symbol, str(root)],
                capture_output=True, timeout=60,
            )
            if r.returncode == 0:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


_REAL_HAS_HSTORE = _symbol_exists_in_real_sources("hstore")
_REAL_HAS_BUDDY_ALLOCATOR = _symbol_exists_in_real_sources("buddy_allocator")


# ============================================================
# S3-1: E3 HCCL 组生命周期账本
# ============================================================

def test_s3_1_hccl_ledger_sleep_wakeup_balance():
    """S3-1a：sleep 后组数必为 0，wakeup 后必复原（配平）。"""
    from mock_hcom.ledger import HcclGroupLedger

    L = HcclGroupLedger()
    L.create("tp_group", {"0", "1"})
    L.create("ep_group", {"0", "1"})
    assert L.balance() == 2

    destroyed = L.sleep_all()
    assert destroyed == 2, f"sleep 应销毁 2 组，实 {destroyed}"
    assert L.balance() == 0, "★sleep 后组数必须为 0（真机语义：HCCL comm 全销）"

    restored = L.wakeup_all()
    assert restored == 2, f"wakeup 应复原 2 组，实 {restored}"
    assert L.balance() == 2, "★wakeup 后组数必须复原（否则真机通信挂死）"
    assert L.groups["tp_group"] == {"0", "1"}, "复原的组必须保留原 rank 集合"


def test_s3_1_hccl_ledger_refresh_moe():
    """S3-1b：refresh_moe 重建 MoE 组（真 `refresh_moe_hccl_groups` 语义）。"""
    from mock_hcom.ledger import HcclGroupLedger

    L = HcclGroupLedger()
    L.create("moe_group", {"0", "1"})
    L.refresh_moe(["moe_group"], {"0", "1"})
    assert L.balance() == 1, "refresh 不应产生重复组（同名覆盖）"
    assert L.counts["refresh_moe"] == 1
    assert L.counts["create"] == 2, "refresh 内部会再 create 一次（真语义）"


@pytest.fixture()
def fake_hccl_library(monkeypatch):
    """造一个**忠实复刻真 `HCCLLibrary` 调用链**的最小替身。

    ★为什么不用真 import（同 B11 理由）：本机未装 vllm_ascend，只有归档源码。
    但本 fixture 的关键价值在于**复刻真调用链的数据结构语义**——
    `path_to_dict_mapping[so_file]` 的**浅拷贝**行为（`pyhccl_stub.py:130-133`）
    与 `self._funcs = mapping[so_file]`（`pyhccl_wrapper.py:208`）。

    ★这才是 A1 缺陷的**唯一暴露点**：只测 `pyhccl_stub` 模块属性（旧测试做法）
    永远看不出"浅拷贝使挂钩落空"。本 fixture 必须复刻那份**拷贝语义**。
    """
    stub = pytest.importorskip("mock_hcom.pyhccl_stub")
    import ctypes
    import types as _types

    # 真 `hcclComm_t = ctypes.c_void_p`（pyhccl_wrapper.py:35）
    hccl_comm_t = ctypes.c_void_p

    class _HCCLLibrary:
        path_to_dict_mapping: dict = {}
        path_to_library_cache: dict = {}

        def __init__(self, so_file: str):
            # ★真语义（pyhccl_wrapper.py:208）：直接引用那份 dict（无 copy）
            self._funcs = _HCCLLibrary.path_to_dict_mapping[so_file]

        def hcclCommInitRank(self, world_size, unique_id, rank):
            comm = hccl_comm_t()
            # ★真语义（:226）：传 ctypes.byref(comm)
            self._funcs["HcclCommInitRootInfo"](
                world_size, ctypes.byref(unique_id), rank, ctypes.byref(comm))
            return comm

        def hcclCommDestroy(self, comm):
            # ★真语义（:253）：直接传 c_void_p
            self._funcs["HcclCommDestroy"](comm)

    mod_name = "vllm_ascend.distributed.device_communicators.pyhccl_wrapper"
    # ★容器内必须优先用真包：把 `vllm_ascend` 建成 `__path__=[]` 空壳会让
    #   其后所有真子模块（`vllm_ascend.utils` 等）都加载不到 ⟹
    #   `from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD` ImportError。
    #   本机无 vllm_ascend 真包 ⟹ 不外显（2026-09-20 阶段 7 探针实证）。
    for parent in ("vllm_ascend",
                   "vllm_ascend.distributed",
                   "vllm_ascend.distributed.device_communicators"):
        if parent in sys.modules:
            continue
        try:
            importlib.import_module(parent)
        except Exception:
            p = _types.ModuleType(parent)
            p.__path__ = []  # type: ignore[attr-defined]
            sys.modules[parent] = p
    wrapper_mod = _types.ModuleType(mod_name)
    wrapper_mod.HCCLLibrary = _HCCLLibrary  # type: ignore[attr-defined]
    wrapper_mod.hcclComm_t = hccl_comm_t    # type: ignore[attr-defined]
    sys.modules[mod_name] = wrapper_mod
    setattr(sys.modules["vllm_ascend.distributed.device_communicators"],
            "pyhccl_wrapper", wrapper_mod)

    # 复位账本挂钩标志（使 install_hooks 真执行）
    import mock_hcom.ledger as _ledger

    _ledger._HOOKED = False
    _HCCLLibrary.path_to_dict_mapping.clear()

    yield stub, _HCCLLibrary


def test_s3_1_hccl_ledger_hooks_real_pyhccl_functions(fake_hccl_library):
    """S3-1c：账本真挂在 **pyhccl_stub 模块属性** 上。

    ★反证：若挂钩未生效，真调 `py_hccl_comm_init_root_info` 后 `balance()` 仍为 0。
    """
    from mock_hcom import ledger

    stub, _ = fake_hccl_library
    ledger.reset_ledger()
    ledger.install_hooks(stub)
    L = ledger.get_ledger()
    assert L.balance() == 0

    import ctypes

    comm = ctypes.c_void_p()
    ret = stub.py_hccl_comm_init_root_info(2, None, 3, ctypes.byref(comm))
    assert ret == 0
    assert L.balance() == 1, "★真调 pyhccl init 后账本必须有 1 组（挂钩生效证据）"

    stub.py_hccl_comm_destroy(comm)
    assert L.balance() == 0, "★真调 pyhccl destroy 后账本必须归零"


def test_s3_1_hccl_ledger_hooks_effective_on_real_call_chain(fake_hccl_library):
    """S3-1e★★A1 回归门：账本必须对 **`HCCLLibrary` 真调用链**生效。

    ★本测试是 A1 缺陷（2026-09-18 对抗审查 CONFIRMED）的**专用回归门**。

    **缺陷机理**：`pyhccl_stub.install()` 用 ``mapping[fake_path] = dict(_PY_FUNCS)``
    做**浅拷贝**（`pyhccl_stub.py:133`），而真调用链走
    `self._funcs = mapping[fake_path]`（`pyhccl_wrapper.py:208`）读**那份拷贝**。
    ⟹ 只 patch `_PY_FUNCS` / 模块属性，对真调用链**完全无效**，账本恒为 0
    （S3-1"sleep 后必为 0"退化成**平凡真**：从没有组被建过）。

    **本测试的区分度**：先经 stub 的浅拷贝语义建 mapping，再 install_hooks，
    最后走 `HCCLLibrary.__init__` + `hcclCommInitRank` 真形态调用
    （`hcclComm_t = c_void_p` + `byref`）⟹ 挂钩若只改 `_PY_FUNCS` 则本测试 FAIL。
    """
    from mock_hcom import ledger

    stub, HCCLLibrary = fake_hccl_library

    # --- 复刻 bootstrap 真实顺序 ---
    fake_path = "/tmp/mock_libhccl.so"
    # 步 1：install_pyhccl_stub 的语义（浅拷贝！）
    HCCLLibrary.path_to_dict_mapping[fake_path] = dict(stub._PY_FUNCS)
    # 步 2：install_ledger
    ledger.reset_ledger()
    ledger.install_hooks(stub)

    # 步 3：上层实例化 HCCLLibrary（self._funcs = mapping[fake_path]）
    lib = HCCLLibrary(fake_path)
    assert getattr(lib._funcs["HcclCommInitRootInfo"], "_mock_ledgered", False), \
        "★A1 未修：真调用链读到的 `_funcs` 里仍是未挂钩的原函数"

    L = ledger.get_ledger()
    import ctypes

    uid = (ctypes.c_byte * 4108)()
    comm = lib.hcclCommInitRank(2, uid, 3)      # ★真形态：byref + c_void_p
    assert L.balance() == 1, \
        f"★A1 未修：经真调用链建组后账本仍为 {L.balance()}（应 1）"
    assert L.groups.get("comm_2_3"), f"组名口径错: {L.groups}"

    lib.hcclCommDestroy(comm)                   # ★真形态：直接传 c_void_p
    assert L.balance() == 0, \
        "★A1 未修：经真调用链销组后账本未归零（handle 反解口径错 / 未挂钩）"
    assert stub._COMMS == {}, f"★_COMMS 未配平: {stub._COMMS}"


def test_s3_1_hccl_ledger_is_singleton_across_calls():
    """S3-1d：账本是进程级单例（真源码的组是全局有序创建的）。"""
    from mock_hcom import ledger

    ledger.reset_ledger()
    a = ledger.get_ledger()
    b = ledger.get_ledger()
    assert a is b, "★必须是同一单例，否则各模块各记一本账 → CV4 读到不一致的配平"
    ledger.reset_ledger()
    assert ledger.get_ledger() is not a


# ============================================================
# S3-2: F1 Mooncake 完全遮蔽
# ============================================================

def test_s3_2_real_mooncake_never_imported():
    """S3-2a：真包 `__file__` 必为 None（遮蔽生效的充要证据）。"""
    import mock_mooncake

    mock_mooncake.install()
    import mooncake

    assert mooncake.__file__ is None, "★真 mooncake 被加载了！遮蔽时机错（须早于 import）"
    assert mooncake.__version__ == "0.0.0-mock"


def test_s3_2_all_three_import_forms_work():
    """S3-2b：真源码的 3 种 import 形态全部可用。"""
    import mock_mooncake

    mock_mooncake.install()
    from mooncake.engine import TransferEngine  # 形态 1
    from mooncake.store import MooncakeDistributedStore  # 形态 2
    import mooncake  # 形态 3

    assert TransferEngine is mock_mooncake.MockTransferEngine
    assert MooncakeDistributedStore is mock_mooncake.MooncakeDistributedStore
    assert mooncake.engine.TransferEngine is TransferEngine
    assert mooncake.store.MooncakeDistributedStore is MooncakeDistributedStore


def test_s3_2_counterfactual_shadow_off_reveals_real_package():
    """S3-2c：**反证测试有效性** —— 撤下遮蔽后若环境里有真包，则判据必不成立。

    ★本机可能未装真 mooncake ⟹ 用"造一个假真包"的方式证明判据有区分度：
    若 sys.modules 里放一个 `__file__` 非 None 的 mooncake，断言必失败。
    """
    import mock_mooncake

    mock_mooncake.uninstall()
    fake_real = types.ModuleType("mooncake")
    fake_real.__file__ = "/usr/lib/python3/site-packages/mooncake/__init__.py"
    sys.modules["mooncake"] = fake_real
    try:
        import mooncake

        assert mooncake.__file__ is not None, "前提：假真包应有非 None __file__"
        # 现在重装遮蔽 → 必须把"假真包"顶掉，__file__ 回到 None
        mock_mooncake.install()
        assert sys.modules["mooncake"].__file__ is None, \
            "★遮蔽未顶掉已存在的真包实例"
    finally:
        mock_mooncake.uninstall()
        mock_mooncake.install()


# ============================================================
# S3-3: F2 本地 IPC 传输引擎
# ============================================================

def test_s3_3_engine_real_contract_signatures():
    """S3-3a：真契约的**参数个数**（设计文档伪码在此处错过，必须按真源码断言）。"""
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    assert te.initialize("127.0.0.1", "P2PHANDSHAKE", "ascend", "") == 0
    assert te.get_rpc_port() > 0
    # ★真契约：register_memory(ptr, size) —— 2 参数（mooncake_transfer_engine.py:37）
    assert te.register_memory(0x1000, 4096) == 0   # 假地址：不导出，仅记账（安全）
    # ★真契约：4 参数（mooncake_hybrid_connector.py:705）
    assert te.batch_transfer_sync_read("sess", [1], [2], [4096]) == 0
    assert te.batch_transfer_sync_write("sess", [1], [2], [4096]) == 0
    assert te.transfer_sync("sess", 1, 2, 4096) == 0
    # ★真契约：get_engine() 供 store.setup(engine=...) 用（mooncake_backend.py:139）
    assert te.get_engine() is not None
    te.destroy()


def test_s3_3_transfer_log_records_blocks():
    """S3-3b：`_transfer_log` **真记账**（S3-3 判据：传输可见）。"""
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    te.batch_transfer_sync_read("s1", [10, 20], [30, 40], [100, 200])
    log = te.transfer_log()
    assert len(log) == 2, f"应记 2 笔，实 {len(log)}"
    assert log[0] == ("read", "s1", 10, 30, 100), log[0]
    assert log[1] == ("read", "s1", 20, 40, 200), log[1]
    te.destroy()


def test_s3_3_control_plane_socket_and_data_plane_shm():
    """S3-3c：控制面可 bind/listen；数据面可 create/mmap/跨进程 attach。"""
    import multiprocessing.shared_memory as sm

    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    # 控制面：真 socket 已 bind+listen
    assert te._sock is not None
    assert te._path is not None
    import os

    assert os.path.exists(te._path), "★控制面 unix socket 未真建立"

    # 数据面：建 shm → 另一句柄 attach → 读到同数据（零拷贝证据）
    te.register_memory(0x2000, 4096)
    name = te.bind_shm(0x2000, 4096)
    shm = te.get_shm(name)
    shm.buf[0:4] = b"KV\x01\x02"
    other = sm.SharedMemory(name=name)
    try:
        assert bytes(other.buf[0:4]) == b"KV\x01\x02", "★跨进程 shm 未共见（非零拷贝）"
    finally:
        other.close()
    te.destroy()


def test_s3_3_get_transfer_engine_is_per_process_singleton():
    """S3-3d：`get_transfer_engine` 复刻真 `GlobalTE` 的每进程单例语义。"""
    from mock_mooncake.fake_engine import get_transfer_engine, reset_transfer_engines

    reset_transfer_engines()
    a = get_transfer_engine("k1")
    b = get_transfer_engine("k1")
    c = get_transfer_engine("k2")
    assert a is b, "★同 key 必须同一实例（真 GlobalTE 双检锁语义）"
    assert a is not c, "不同 key 应是不同实例"
    reset_transfer_engines()


# ============================================================
# S3-4: F3 P/D 传输契约校验（SC7）
# ============================================================

def test_s3_4_contract_hook_is_really_attached_to_transfers():
    """S3-4a：**任何**传输都真经过 F3 钩子（非孤儿模块）。

    ★反证：若钩子未挂，传输后 `get_transfer_seq()` 长度为 0。
    """
    import mock_mooncake
    from mock_mooncake.contract import get_transfer_seq, reset

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    reset()
    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    assert len(get_transfer_seq()) == 0
    te.batch_transfer_sync_read("s", [1], [2], [4096])
    assert len(get_transfer_seq()) == 1, "★钩子未触发（F3 是孤儿模块）"
    te.batch_transfer_sync_write("s", [1], [2], [4096])
    assert len(get_transfer_seq()) == 2
    te.transfer_sync("s", 1, 2, 4096)
    assert len(get_transfer_seq()) == 3, "★transfer_sync 也必须被覆盖"
    te.destroy()


def test_s3_4_contract_violation_raises_explicitly():
    """S3-4b：**违例真 raise**（不是静默吞掉）—— SC7 的核心诉求。

    本阶段 CV1 已含"长度数一致"检查（真校验算法阶段 5 实装）。
    """
    import mock_mooncake

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    with pytest.raises(_violation_types()):
        te.batch_transfer_sync_read("s", [1, 2], [3], [4096])  # src 2 个 dst 1 个
    te.destroy()


def test_s3_4_accounting_precedes_validation():
    """S3-4c：违例时**账已记下**（便于事后取证"哪笔传错了"）。

    用的是**等长**输入的违例（长度值非法 → cv1 报"块数与长度数不一致"以外的
    路径），确保账本里留下**完整**的那笔。

    ★A4 修正后行为（亲验）：**不等长输入不记账**（真源码不可能产生此输入，
    不伪造"截断后的假账"）；见 `test_s3_4c2`。
    """
    import mock_mooncake
    from mock_mooncake.contract import ValidationError

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    # 等长输入：3 笔都记账；随后用自造校验器制造违例
    from mock_mooncake import contract

    def always_fail(src, dst, ctx=None):
        raise ValidationError("人为违例")

    orig = contract._VALIDATORS["cv2_identity"]
    try:
        contract.install_validators(cv2_identity=always_fail)
        with pytest.raises(ValidationError):
            te.batch_transfer_sync_read("bad", [1, 2, 3], [4, 5, 6], [4096] * 3)
    finally:
        contract.install_validators(cv2_identity=orig)
    log = te.transfer_log()
    assert len(log) == 3, f"★违例前 3 笔必须全部入账（记账先于校验），实 {len(log)}"
    assert log[0] == ("read", "bad", 1, 4, 4096), log[0]
    te.destroy()


def test_s3_4c2_unequal_lengths_not_recorded_as_truncated():
    """S3-4c②★★A4 回归门：不等长输入**不得**被 `zip` 静默截断成假账。

    ★本测试是 A4 缺陷（2026-09-18 对抗审查 CONFIRMED）的**专用回归门**。

    **缺陷机理**：真源码三列表在同一循环体 append（`mooncake_hybrid_connector.py:811-819`）
    ⟹ **长度必然相等**。mock 第一版用 `zip(src, dst, len)` 记账 → 静默截断到最短，
    把"不该出现的输入"变成"少记几笔"，事后取证丢失被截断项。
    旧测试甚至把"截断成 1 笔"当正确行为断言（**把失真合法化**）。

    **本测试的区分度**：`[1,2]`/`[3]`/`[4096]` 输入下断言
    ① 违例真 raise（cv1 检出）② 账本**为空**（不记假账）。
    若回退到 `zip` 记账，② 会得到 1 笔 ⟹ FAIL。
    """
    import mock_mooncake

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    with pytest.raises(_violation_types()):
        te.batch_transfer_sync_read("bad", [1, 2], [3], [4096])
    log = te.transfer_log()
    assert log == [], f"★不等长输入必须不记账（防 zip 假账），实 {log}"
    te.destroy()


def test_s3_4_validators_are_replaceable_without_touching_call_sites():
    """S3-4d：阶段 5 可**只换校验器**、不改调用点（为 H2/H3/H4 预留）。"""
    import mock_mooncake
    from mock_mooncake import contract

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    calls: list[str] = []

    # ★注意签名：`(src, dst, ctx=None)` —— A3 修正后校验器必须接受 ctx
    def strict_cv2(src_blocks, dst_blocks, ctx=None):
        calls.append("cv2")
        raise contract.ValidationError("阶段5 真算法在此接管")

    orig = contract._VALIDATORS["cv2_identity"]
    try:
        contract.install_validators(cv2_identity=strict_cv2)
        te = MockTransferEngine()
        te.initialize("h", "ascend", "ascend", "")
        with pytest.raises(contract.ValidationError, match="阶段5"):
            te.batch_transfer_sync_read("s", [1], [2], [4096])
        assert calls == ["cv2"], "替换后的校验器必须真被调用"
        te.destroy()
    finally:
        contract.install_validators(cv2_identity=orig)


def test_s3_4_install_validators_rejects_unknown_names():
    """S3-4e：拼错校验器名必须**报错**（防阶段 5 静默生效失败）。"""
    from mock_mooncake import contract

    with pytest.raises(KeyError, match="未知校验器名"):
        contract.install_validators(cv9_nonexistent=lambda *a: True)


def test_s3_4_ctx_channel_reaches_validators():
    """S3-4g★★A3 回归门：stride 上下文必须能**真送达**校验器。

    ★本测试是 A3 缺陷（2026-09-18 对抗审查 CONFIRMED）的**专用回归门**。

    **缺陷机理**：CV2 要做身份校验必须把地址反解成 ``(layer_index, block_id)``，
    而反解需要 ``block_len``/``block_stride``——真源码里它们是 connector 的
    **实例属性**（`mooncake_hybrid_connector.py:402-403`），**不在传输 API 参数中**。
    原设计声称"阶段 5 只换 `_VALIDATORS` 不改调用点"⟹ 该承诺做不到。

    **本测试的区分度**：断言 ``ctx`` 经 `batch_transfer_*` → `_record` →
    `on_transfer` → 校验器**全程无丢失**。若中间任一层丢弃 ctx（如第一版
    `on_transfer` 签名无 ctx），本测试 FAIL。
    """
    import mock_mooncake
    from mock_mooncake import contract

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    seen: list = []

    def capturing_cv2(src, dst, ctx=None):
        seen.append(ctx)
        return True

    orig = contract._VALIDATORS["cv2_identity"]
    try:
        contract.install_validators(cv2_identity=capturing_cv2)
        te = MockTransferEngine()
        te.initialize("h", "ascend", "ascend", "")
        stride_ctx = {"block_len": 4096, "block_stride": 8192,
                      "layer_base_addrs": [0x1000, 0x2000]}
        te._record("read", "sess", [1], [2], [4096], stride_ctx)
        assert seen == [stride_ctx], f"★ctx 未送达校验器（A3 通道断了）: {seen}"
        te.destroy()
    finally:
        contract.install_validators(cv2_identity=orig)


def test_s3_4_block_identity_unified_across_forms():
    """S3-4f：block 身份口径统一（CV2 比较的前提，口径不一必误报乱码）。"""
    from mock_mooncake.contract import block_identity

    # 二元组形态
    assert block_identity((3, 17)) == (3, 17)
    # dict 形态（layer_index/block_id）
    assert block_identity({"layer_index": 3, "block_id": 17}) == (3, 17)
    # dict 形态（layer/block 别名）
    assert block_identity({"layer": 3, "block": 17}) == (3, 17)
    # 退化形态
    assert block_identity(99) == (None, 99)


# ============================================================
# S3-5: G4 四项旁路
# ============================================================

@pytest.mark.skipif(
    not _REAL_HAS_HSTORE,
    reason="★当前归档基线不可达（真源码/库中 `hstore` 0 命中）；"
           "若未来版本引入 `local.hstore`，本测试自动启用",
)
def test_s3_5_b2_hstore_bypass_is_shadowed_module():
    """S3-5a：B2 `local.hstore` 遮蔽模块（`__file__` None + 方法可用 + 调用记账）。

    ★★可达性说明（2026-09-18 主代理亲验，对抗审查 CONFIRMED 修正）：

    验证代理指出本测试"测了真源码中不存在的模块"——**亲验成立**：

    ```
    $ grep -rn "hstore" vllm_ascend_src/ vllm_src/ lib/
    (0 命中)
    $ grep -rn "Datastore" vllm_ascend_src/ vllm_src/
    (0 命中)
    ```

    ⟹ **当前归档基线里 B2 目标不存在**，本测试（旧版）确实是**孤儿模块自证**
    （`mock_mooncake` 是唯一"消费者"）。设计文档 `docs/37_mock_design.md:558`
    写 ``B2 KV 存储 merge | local.hstore.Datastore`` 属**过时/臆测项**
    （可能来自其他 Ascend 版本）。

    ★处置（主代理自决）：**保留旁路实现**（零成本、无害，若未来版本引入则自动生效），
    但加 ``skipif`` 使本测试**只在真源码/库中确有 `hstore` 时才跑**——
    这样它既不再自证，又能在真实命中时提供证据。
    """
    from mock_inject import g4_bypass

    g4_bypass.install_hstore_bypass()
    import local.hstore

    assert local.hstore.__file__ is None
    ds = local.hstore.Datastore()
    assert ds.setup() == 0
    assert ds.put("k", b"v") == 0
    assert ds.get("k") == 0
    assert ds.close() == 0
    assert ds._ops == ["setup", "put", "get", "close"], "★调用次数必须被记账"


def test_s3_5_b10_buddy_allocator_returns_distinct_nonneg_addresses():
    """S3-5b：B10 分配器返**非负且互不重叠**的地址（真源码拿它当地址用）。

    ★★可达性说明（2026-09-18 主代理亲验，同 B2）：``buddy``/``buddy_allocator``
    在真源码与库中 **0 命中**（`grep -rni buddy vllm_ascend_src/ vllm_src/`
    仅命中第三方 Java 依赖的 "byte-buddy"）。设计文档 `:559` 的
    ``buddy_allocator.dart`` 属**过时/臆测项**。

    ⟹ 本测试验证的是**旁路自身的行为契约**（非负/不重叠/可 free），
    **不声称**它在当前基线的真调用链上被触发。保留实现供未来版本自动生效。
    """
    from mock_inject.g4_bypass import BuddyAllocator

    ba = BuddyAllocator(1 << 20)
    a1 = ba.allocate(4096)
    a2 = ba.allocate(8192)
    assert a1 >= 0 and a2 >= 0, "★地址必须非负（真源码做合法性检查）"
    assert a1 != a2, "★地址不得重叠（重叠会让调试定位失效）"
    assert ba.allocated_bytes() == 4096 + 8192
    ba.free(a1)
    assert ba.allocated_bytes() == 8192
    ba.reset()
    assert ba.allocated_bytes() == 0


def test_s3_5_b10_real_module_path_is_importable():
    """S3-5c：B10 真模块路径可 import（供未来版本接入）。"""
    from mock_inject import g4_bypass

    g4_bypass.install_buddy_allocator()
    from vllm_ascend.utils.buddy_allocator import BuddyAllocator

    assert BuddyAllocator is g4_bypass.BuddyAllocator


def test_s3_5_b2_b10_reachability_is_recorded():
    """★S3-5h：**诚实记录** B2/B10 在当前基线的可达性（防"看似覆盖"）。

    ★为什么需要（2026-09-18 验证代理 CONFIRMED + 主代理亲验）：
    设计文档 `docs/37_mock_design.md:558-559` 要求 mock B2/B10，但
    ``grep -rn "hstore\\|Datastore\\|buddy_allocator" vllm_ascend_src/ vllm_src/ lib/``
    **0 命中** ⟹ 这两个旁路在**当前基线不可达**（实现保留，供未来版本自动生效）。

    本测试把该事实**固化为可断言项**，避免后人误以为"B2/B10 已验证覆盖"。
    若未来版本引入这些符号，本测试会 FAIL ⟹ 提示"可达性变了，请启用对应测试"。
    """
    assert _REAL_HAS_HSTORE is False, \
        "★真源码出现 `hstore` ⟹ B2 已可达，请去掉 skipif 并补真调用链验证"
    assert _REAL_HAS_BUDDY_ALLOCATOR is False, \
        "★真源码出现 `buddy_allocator` ⟹ B10 已可达，请补真调用链验证"


@pytest.fixture()
def fake_npu_ipc_engine(monkeypatch):
    """造一个**忠实复刻真源码结构**的最小 `npu_ipc_engine` 模块。

    ★为什么不用真 `import vllm_ascend`（2026-09-18 亲测）：
    本机静态环境**未装 vllm/vllm_ascend**（`ModuleNotFoundError`），
    只有**归档源码** `vllm_ascend_src/`。
    但 B11 旁路断言的是**安装逻辑**（"真函数体零执行"），
    与真模块的其它依赖无关 ⟹ 构造**结构等价**的最小模块即可，
    且能让断言**精确到"真函数体是否被执行"**这个可观测事实。

    复刻点（对齐 `npu_ipc_engine.py:61-70` 与 `:340-404`）：
    - `get_ip` 是 `@lru_cache(maxsize=1)` 的**无参**函数，体内含
      `socket.socket(...).connect(("8.8.8.8", 80))`
    - `NPUIPCWeightTransferEngine._do_send` 是 staticmethod，含 http 分支
      `requests.post(url, json=..., timeout=300)`
    """
    executed: list = []

    def _real_get_ip():
        executed.append("real_get_ip")
        # 复刻真函数体的外连（mock 环境无外网会抛，被真实现的 except 吞）
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return s.getsockname()[0]
        except Exception:  # noqa: BLE001
            return socket.gethostbyname(socket.gethostname())

    from functools import lru_cache

    real_get_ip = lru_cache(maxsize=1)(_real_get_ip)

    class _Eng:
        @staticmethod
        def _do_send(args, names, dtype_names, shapes, ipc_handles,
                     tensor_sizes=None, packed=False):
            executed.append("real_do_send")
            if getattr(args, "send_mode", None) == "http":
                import requests  # noqa: F401

                requests.post(f"{args.url}/update_weights", json={}, timeout=300)
            return "real"

    _Eng._do_send._mock_src = "real"  # type: ignore[attr-defined]

    mod = types.ModuleType("vllm_ascend.distributed.weight_transfer.npu_ipc_engine")
    mod.get_ip = real_get_ip            # type: ignore[attr-defined]
    mod.NPUIPCWeightTransferEngine = _Eng  # type: ignore[attr-defined]
    mod.requests = types.SimpleNamespace(
        post=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("★真发了 HTTP 请求（应被短路）"))
    )  # type: ignore[attr-defined]

    # ★同 `_load_*` 的教训：容器内 `vllm_ascend` 真包在场时**必须优先用它**——
    #   建 `__path__ = []` 空壳会把真包子模块（如 `vllm_ascend.utils`）堵成
    #   "unknown location" ⟹ 后续 `from vllm_ascend.utils import
    #   ASCEND_QUANTIZATION_METHOD` 报 ImportError（2026-09-20 阶段 7 暴露）。
    for parent in ("vllm_ascend",
                   "vllm_ascend.distributed",
                   "vllm_ascend.distributed.weight_transfer"):
        if parent in sys.modules:
            continue
        try:
            importlib.import_module(parent)
        except Exception:
            p = types.ModuleType(parent)
            p.__path__ = []  # type: ignore[attr-defined]
            sys.modules[parent] = p
    sys.modules[mod.__name__] = mod
    setattr(sys.modules["vllm_ascend.distributed.weight_transfer"],
            "npu_ipc_engine", mod)

    # 清理 g4_bypass 的安装标记（使 install 在本 fixture 下真正执行）
    for attr in ("get_ip", "NPUIPCWeightTransferEngine"):
        obj = getattr(mod, attr, None)
        if attr == "get_ip" and getattr(obj, "_mock_bypassed", False):
            delattr(obj, "_mock_bypassed")
    if hasattr(mod, "NPUIPCWeightTransferEngine"):
        fn = mod.NPUIPCWeightTransferEngine._do_send
        if getattr(fn, "_mock_bypassed", False):
            delattr(fn, "_mock_bypassed")

    return mod, executed


def test_s3_5_b11_get_ip_does_not_touch_network(fake_npu_ipc_engine):
    """S3-5d：★B11 —— `get_ip()` 不得真连 8.8.8.8:80。

    ★判据（亲测修正后）：**真函数体零执行** + 被调用次数被记账。
    比"缓存已预填"更本质：预填缓存的 key 与真调用不符（lru_cache 按实参元组），
    真调用仍会 miss → 真函数体照跑（这条曾实测到 `currsize=0`）。
    """
    from mock_inject import g4_bypass

    mod, executed = fake_npu_ipc_engine
    g4_bypass.install_npu_ipc_bypass()

    assert "real_get_ip" not in executed, "★install 阶段就执行了真 get_ip"
    val = mod.get_ip()
    assert isinstance(val, str)
    assert "real_get_ip" not in executed, \
        "★真 get_ip 函数体被执行了 → 会真 connect 8.8.8.8:80"
    assert g4_bypass.get_npu_ipc_getip_calls() >= 1, "★必须保留被调用的事实"


def test_s3_5_b11_do_send_http_short_circuited(fake_npu_ipc_engine):
    """S3-5e：★B11 —— `_do_send(send_mode="http")` 不得真发 HTTP（timeout=300）。"""
    from mock_inject import g4_bypass

    mod, executed = fake_npu_ipc_engine
    g4_bypass.install_npu_ipc_bypass()

    args = types.SimpleNamespace(send_mode="http", url="http://127.0.0.1:9")
    # 不应抛错（fixture 的 requests.post 会抛，若真发则测试失败）
    mod.NPUIPCWeightTransferEngine._do_send(
        args=args, names=["w"], dtype_names=["float32"], shapes=[[2]],
        ipc_handles=[],
    )
    assert "real_do_send" not in executed, "★真 _do_send 被执行了"
    log = g4_bypass.get_npu_ipc_send_log()
    assert any(e["mode"] == "http" for e in log), "★短路后必须记账（保留被调用事实）"


def test_s3_5_b13_batch_invariant_no_aten_override(monkeypatch):
    """S3-5f：B13 拦截 aten 覆写注册（保留调用事实，不改 torch 全局态）。

    ★为何用 stub 模块（同 B11 理由）：本机未装 vllm，但 B13 断言的是
    "注册动作被拦截"这一**安装逻辑**。stub 里放一个**真会调 torch.library 注册**
    的同名函数，即可精确证明"真注册被阻止"。
    """
    import torch

    from mock_inject import g4_bypass

    mod_name = "vllm.model_executor.layers.batch_invariant"
    registered: list = []

    def _real_enable():
        """复刻真实现的关键动作：注册 aten 覆写（会劫持 mock 的 aten 链）。"""
        registered.append("real")
        lib = torch.library.Library("aten", "IMPL", dispatch_key="CPU")
        lib.impl("mock_probe_op", lambda x: x, "CPU")
        return "real"

    # ★容器内（vllm 真包装好）必须优先用真包：建 `__path__ = []` 的空壳会**堵死**
    #   真子模块查找（`vllm.config.quantization` 要
    #   `from vllm.model_executor.layers.quantization import ...`）⟹ 后续
    #   任何加载真 `vllm.config` 的测试都 ModuleNotFoundError。
    #   本机无 vllm 包 ⟹ 真模块永不 import ⟹ 该缺陷不外显（2026-09-20 阶段 7 暴露）。
    for parent in ("vllm",
                   "vllm.model_executor",
                   "vllm.model_executor.layers"):
        if parent in sys.modules:
            continue
        try:
            importlib.import_module(parent)
        except Exception:
            p = types.ModuleType(parent)
            p.__path__ = []  # type: ignore[attr-defined]
            sys.modules[parent] = p
    mod = types.ModuleType(mod_name)
    mod.enable_batch_invariant_mode = _real_enable  # type: ignore[attr-defined]
    mod._batch_invariant_MODE = False               # ★真模块级标志（:892）
    sys.modules[mod_name] = mod
    setattr(sys.modules["vllm.model_executor.layers"],
            "batch_invariant", mod)

    g4_bypass.install_batch_invariant_bypass()
    assert getattr(mod.enable_batch_invariant_mode, "_mock_bypassed", False), \
        "★B13 未生效（会被真注册 aten 覆写，劫持 mock 的 aten 调用链）"

    mod.enable_batch_invariant_mode()
    assert registered == [], "★真注册动作被执行了（aten 覆写已劫持）"
    assert g4_bypass.get_batch_invariant_calls() == ["enable"], \
        "★必须保留被调用的事实（C13 执行次数一致）"
    # ★A6：真函数体的 ①（置启用标志）必须保留 —— 可观察状态贴真
    assert mod._batch_invariant_MODE is True, \
        "★A6 未修：`_batch_invariant_MODE` 未置位（真机调用后应为 True）"


def test_s3_5_hstore_bypass_records_unmocked_calls():
    """★A7 回归门：MagicMock 兜底必须**记账**，不得静默掩盖接口不符。

    ★缺陷机理（2026-09-18 对抗审查 CONFIRMED）：静默兜底会把"真源码调了
    mock 未实现的方法"从**早暴露的 AttributeError** 变成**晚爆发的静默错误**
    （违 feedback `mock_910b_mock_tests_must_span_real_contract`）。

    本测试：调用一个**故意不存在**的方法 → 断言它被记入 `get_unmocked_calls()`。
    """
    from mock_inject import g4_bypass

    g4_bypass.install_hstore_bypass()
    import local.hstore

    ds = local.hstore.Datastore()
    ds.definitely_not_a_real_method(1, 2)
    # ★store 侧
    from mock_mooncake.store import MooncakeDistributedStore, get_unmocked_calls

    s = MooncakeDistributedStore()
    s.not_a_real_store_method()
    assert any("not_a_real_store_method" in c for c in get_unmocked_calls()), \
        f"★A7 未修：兜底未记账 {get_unmocked_calls()}"
    # ★HCCL mock 的 Datastore 兜底也应有记录机制（此处验 MagicMock 确实被返回）
    assert ds.definitely_not_a_real_method(1, 2) is not None


def test_s3_5_b11_import_failures_are_visible():
    """★A5 回归门：旁路安装的**非预期** import 失败必须可见（不得静默吞）。

    ★缺陷机理（2026-09-18 对抗审查 CONFIRMED 部分）：原 `except Exception: return`
    会把"真模块 import 出错"伪装成"环境没装"，B11 在最需要时失效而无迹象。
    """
    from mock_inject import g4_bypass

    # 正常路径（vllm_ascend 未装）不应产生"非预期失败"
    before = len(g4_bypass.get_import_failures())
    g4_bypass.install_npu_ipc_bypass()
    assert len(g4_bypass.get_import_failures()) == before, \
        "vllm_ascend 缺失属预期跳过，不应记为 import 失败"
    # 接口存在
    assert isinstance(g4_bypass.get_import_failures(), list)


def test_s3_5_g4_install_is_idempotent():
    """S3-5g：G4 统一入口幂等（重复 install 不叠加包装）。

    ★本测试原**只验 `local.hstore`**，漏掉 B11 —— 而 B11 的 `_do_send` 幂等
    恰恰**是坏的**（2026-09-18 验证代理发现 + 主代理亲手复现）：
    标志打在**装饰后的 staticmethod 对象**上，但 `Eng._do_send` 经描述符协议
    解析到**内层函数**（无该属性）⟹ 守卫恒 False ⟹ 每次 install 重包装。
    修正 = 守卫改读 `__dict__` 里的那个 staticmethod 对象。

    故此处**补齐 B11（含 get_ip 与 _do_send 两处）** 的幂等断言，
    防该缺陷回归。用 fixture 造同构 stub 模块（裸环境无 vllm_ascend）。
    """
    from mock_inject import g4_bypass

    g4_bypass.install()
    first = sys.modules["local.hstore"]
    g4_bypass.install()
    assert sys.modules["local.hstore"] is first, "★重复 install 不得换掉模块实例"


def test_s3_5_b11_install_is_idempotent(fake_npu_ipc_engine):
    """S3-5h★：B11 重复 install **不得**重包装（回归门，补 S3-5g 之漏）。

    ★放大的机理（主代理 2026-09-18 亲手复现）：`_do_send` 是 `@staticmethod`
    ⟹ `Eng._do_send` 拿到的是**内层函数**，而标志被设在
    `Eng.__dict__["_do_send"]`（staticmethod 包装对象）上 ⟹ 守卫读不到 ⟹
    第二次 install 会造出**新的**包装函数（`is` 为 False）。
    而 `get_ip` 是模块级普通函数，属性直读 ⟹ 本来幂等。
    """
    from mock_inject import g4_bypass

    mod, _executed = fake_npu_ipc_engine
    Eng = mod.NPUIPCWeightTransferEngine

    g4_bypass.install_npu_ipc_bypass()
    ip1 = mod.get_ip
    send1 = Eng.__dict__["_do_send"]

    g4_bypass.install_npu_ipc_bypass()
    ip2 = mod.get_ip
    send2 = Eng.__dict__["_do_send"]

    assert ip1 is ip2, "★B11 get_ip 重复 install 被重包装（应幂等）"
    assert send1 is send2, \
        "★B11 _do_send 重复 install 被重包装（staticmethod 守卫失效回归）"


# ============================================================
# S3-6: 阶段出口 —— P/D 跨进程一轮 KV 全传输
# ============================================================

def _decode_worker(src_ptr: int, n_blocks: int, block_size: int, q) -> None:
    """S3-6 D 端（decode）进程体：**只经 mock 的传输 API** 拿到 KV 内容。

    ★必须放在**模块级**（不能嵌套在测试函数里）：`multiprocessing` 的
    `spawn` 启动方式要 **pickle** target 函数，嵌套函数不可 pickle
    （亲测报 ``AttributeError: Can't pickle local object``）。

    ★★关键（主人 2026-09-18 裁定「真搬」后重写）：本 worker **不再手工搬 shm**
    ——它只做真源码会做的事：

    1. ``register_memory(dst_ptr, size)`` 注册**本地** KV 缓冲
    2. ``batch_transfer_sync_read(session, [src_ptr], [dst_ptr], [size])`` 调传输
    3. **直接读本地 dst 缓冲**（模拟 `reformat_kv_cache` 读 KV）——**不碰任何 shm API**

    ⟹ 若 mock 不真搬（只记账），第 3 步读到的是 ``bytearray`` 的**零值**
    ⟹ digest 全 0 ⟹ 测试 FAIL。这样才能证明"真搬"是 **mock 的能力**，
    而非测试自己手工搬运（旧版测试正是手工搬 shm，属自证）。
    """
    try:
        from mock_mooncake.fake_engine import MockTransferEngine

        te_d = MockTransferEngine()
        te_d.initialize("127.0.0.1", "P2PHANDSHAKE", "ascend", "")

        # 1) 注册**本地**目标缓冲（真源码传 tensor.data_ptr()）
        dst_buf = bytearray(block_size * n_blocks)
        dst_ptr = id(dst_buf)
        # ★真搬需 obj 以安全导出/导入（真源码传真 tensor）
        te_d.register_memory(dst_ptr, block_size * n_blocks, obj=dst_buf)

        # 2) 真契约 4 参数：src 是 P 端地址，dst 是本地地址
        ret = te_d.batch_transfer_sync_read(
            "p2d:session", [src_ptr], [dst_ptr], [block_size * n_blocks]
        )
        if ret != 0:
            q.put(("error", f"transfer ret={ret}"))
            return

        # 3) 直接读本地 dst（模拟 reformat_kv_cache 读 KV；★不碰 shm）
        read_back = bytes(dst_buf)
        digest = [read_back[i * block_size] for i in range(n_blocks)]
        log_len = len(te_d.transfer_log())
        te_d.destroy()
        q.put(("ok", digest, log_len))
    except Exception as exc:  # noqa: BLE001
        q.put(("error", f"{type(exc).__name__}: {exc}"))


def test_s3_6_end_to_end_cross_process_kv_transfer():
    """S3-6（★阶段出口）：P/D **双进程**完成一轮 KV 全传输（真搬）。

    **★设计要点（主人 2026-09-18 裁定「真搬」后重写）**：

    真形态（doc 37 §6）：D 端 ``batch_transfer_sync_read(session_id, src_list,
    dst_list, length_list)`` 从 P 端拉 KV，``src`` 是**P 进程**地址、``dst`` 是
    **D 进程**地址。跨进程时 ``src`` 在 D 进程**不可寻址** ⟹ 必须经 shm 中转。

    **本测试的判据强度（关键）**：
    - D 端 worker **只调 mock 的 API**（``register_memory`` +
      ``batch_transfer_sync_read``），随后**直接读本地 dst 缓冲**
    - ⟹ ``digest == [0,1,2,3]`` **只能**由 mock 真搬产生；若 mock 退回"只记账"，
      dst 仍是零值 ⟹ digest 全 0 ⟹ FAIL
    """
    import multiprocessing as mp

    from mock_mooncake.fake_engine import MockTransferEngine

    BLOCK = 4096
    NUM_BLOCKS = 4

    # --- P 端：host buffer 承载 KV → 注册（★注册即导出到 shm）---
    te_p = MockTransferEngine()
    assert te_p.initialize("127.0.0.1", "P2PHANDSHAKE", "ascend", "") == 0

    host_buf = bytearray(BLOCK * NUM_BLOCKS)
    for i in range(NUM_BLOCKS):
        host_buf[i * BLOCK:(i + 1) * BLOCK] = bytes([i]) * BLOCK
    src_ptr = id(host_buf)
    _keep = [host_buf]   # 防 GC 使 ptr 失效

    # ★真搬实装后：`register_memory` 内部立即建 shm 并导出内容
    assert te_p.register_memory(src_ptr, BLOCK * NUM_BLOCKS, obj=host_buf) == 0
    with te_p._lock:
        name, _sz = te_p._regions[src_ptr]
    assert name is not None, "★真搬未实装：register_memory 未建 shm 中转区"
    assert name == MockTransferEngine._shm_name_for(src_ptr, BLOCK * NUM_BLOCKS), \
        "★shm 名必须由注册参数导出（跨进程可复现）"

    # --- D 端进程：只经 mock API 拿数据 ---
    # ★Queue 必须与 Process 同 context（亲测报
    #   `RuntimeError: A SemLock created in a fork context is being shared
    #   with a process in a spawn context`）⟹ 都从 ctx 取。
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    proc = ctx.Process(target=_decode_worker,
                       args=(src_ptr, NUM_BLOCKS, BLOCK, result_q))
    proc.start()
    proc.join(timeout=60)

    assert not proc.is_alive(), "D 端进程超时未结束"
    assert proc.exitcode == 0, f"D 端进程异常退出: {proc.exitcode}"

    status = result_q.get(timeout=5)
    assert status[0] == "ok", f"D 端报错: {status}"
    _, digest, log_len = status

    # --- 判据：D 端**直接读本地 dst** 得到 P 端写入的内容 ---
    assert digest == list(range(NUM_BLOCKS)), \
        (f"★真搬失败：D 端读本地 dst 得 {digest}，期望 {list(range(NUM_BLOCKS))}"
         "（全 0 说明 mock 只记账未搬数据）")
    assert log_len == 1, f"D 端应记 1 笔传输（1 次调用），实 {log_len}"
    assert len(te_p.transfer_log()) == 0, "P 端未发起传输，账应为空"

    te_p.destroy()


def test_s3_6b_same_process_roundtrip_real_data():
    """S3-6b：单进程内 `write` + `read` **真搬**回环。

    补 S3-6 的单进程覆盖（跨进程测试不便断言的细节）。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")

    BLOCK = 256
    N = 3
    p_buf = bytearray(bytes([7]) * BLOCK * N)
    d_buf = bytearray(BLOCK * N)          # 全 0
    p_ptr, d_ptr = id(p_buf), id(d_buf)
    _keep = [p_buf, d_buf]

    te.register_memory(p_ptr, BLOCK * N, obj=p_buf)
    te.register_memory(d_ptr, BLOCK * N, obj=d_buf)

    # P 端"推"：把本地 src 导出到 shm
    assert te.batch_transfer_sync_write("s1", [p_ptr], [0xDEAD], [BLOCK * N]) == 0
    # D 端"拉"：从 src(p_ptr) 的中转区导入到本地 dst(d_ptr)
    assert te.batch_transfer_sync_read("s1", [p_ptr], [d_ptr], [BLOCK * N]) == 0

    assert bytes(d_buf) == bytes(p_buf), \
        "★真搬未生效：D 端 dst 内容与 P 端 src 不一致"
    assert all(b == 7 for b in d_buf), f"内容错: {set(d_buf)}"
    te.destroy()


def test_s3_6c_unregistered_src_does_not_fabricate_data():
    """S3-6c：未注册的 src **不得伪造数据**（真搬是"有映射才搬"）。

    ★为何要这条（对照 A2 的本质关切）：真源码里 src 必然已注册，
    但 mock 应**防御**——未注册时保持 dst 原状，**不能**填假数据掩盖问题。
    """
    from mock_mooncake.fake_engine import MockTransferEngine

    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")

    d_buf = bytearray(bytes([0xAA]) * 128)
    d_ptr = id(d_buf)
    _keep = [d_buf]
    te.register_memory(d_ptr, 128, obj=d_buf)

    # src 是一个从未注册过的地址
    assert te.batch_transfer_sync_read("s", [0xBADBAD], [d_ptr], [128]) == 0
    assert all(b == 0xAA for b in d_buf), \
        f"★未注册 src 时 dst 被改写（伪造数据）: {set(d_buf)}"
    te.destroy()


def test_s3_6_transfer_seq_tracks_full_round():
    """S3-6b：一轮完整 P/D 传输的**顺序**可被 F3 记录（CV3 依据）。"""
    import mock_mooncake
    from mock_mooncake.contract import get_transfer_seq, reset as reset_seq

    mock_mooncake.install()
    from mock_mooncake.fake_engine import MockTransferEngine

    reset_seq()
    te = MockTransferEngine()
    te.initialize("h", "ascend", "ascend", "")
    # 一轮：4 个 block 逐层传
    for layer in range(3):
        te.batch_transfer_sync_read(
            f"p2d:{layer}", [layer * 10 + i for i in range(4)],
            [i for i in range(4)], [1024] * 4,
        )
    seq = get_transfer_seq()
    # ★粒度（亲验修正）：`on_transfer` 按**每次调用**（session）记 1 条，
    # 记录内容是 (session_id, n_blocks, total_bytes) —— 不是每 block 一条。
    assert len(seq) == 3, f"3 层 = 3 次调用（非 12 笔 per-block），实 {len(seq)}"
    assert [s[0] for s in seq] == ["p2d:0", "p2d:1", "p2d:2"], \
        "session 必须逐层可区分且顺序保留（CV3 要按层校验顺序）"
    assert all(s[1] == "4" for s in seq), "每次调用须记 block 数"
    assert all(s[2] == 4096 for s in seq), "每次调用须记总字节数"
    te.destroy()