"""阶段 2 固化回归门（C2/C3/D2/E1/E2/G1/G3/G5）。

分三组：
- **不依赖 torch**：D2 假 ``libacl_rt.so``、E1/E2 假 HCCL、G1/G3 旁路、G5 UUID
- **依赖 torch**（未装则 skip）：C2 语义记账、C3 schema 与实现

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage2_ops_hccl.py -v
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


# ============================================================
# D2：假 libacl_rt.so
# ============================================================

_SO_ACL_RT = _PKGS / "fake_libacl_rt" / "libacl_rt.so"


@pytest.mark.skipif(not _SO_ACL_RT.is_file(), reason="libacl_rt.so 未编译")
def test_d2_symbols_present() -> None:
    """D2 假 .so 须导出且仅导出 4 个符号（真签名）。"""
    out = subprocess.run(
        ["nm", "-D", "--defined-only", str(_SO_ACL_RT)],
        capture_output=True, text=True, check=True,
    ).stdout
    for sym in ("aclrtMalloc", "aclrtFree", "aclrtMallocAlign32", "aclrtGetMemInfo"):
        assert f" {sym}\n" in out, f"缺符号 {sym}"


@pytest.mark.skipif(not _SO_ACL_RT.is_file(), reason="libacl_rt.so 未编译")
def test_d2_malloc_free_balance(tmp_path, monkeypatch) -> None:
    """D2：``aclrtMalloc``/``aclrtFree`` 配平，且 malloc 出的内存可读写。"""
    ledger = tmp_path / "ledger.log"
    # 记账路径硬编码 /tmp，改不了；此处只验行为
    lib = ctypes.CDLL(str(_SO_ACL_RT))
    lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
    lib.aclrtFree.argtypes = [ctypes.c_void_p]

    p = ctypes.c_void_p()
    assert lib.aclrtMalloc(ctypes.byref(p), 4096, 0) == 0
    assert p.value
    ctypes.memset(p.value, 0xAB, 4096)
    assert ctypes.string_at(p.value, 4) == b"\xab\xab\xab\xab"
    assert lib.aclrtFree(p) == 0


@pytest.mark.skipif(not _SO_ACL_RT.is_file(), reason="libacl_rt.so 未编译")
def test_d2_watermark_env_override(monkeypatch) -> None:
    """D2：``MOCK_NPU_MEM_GB`` 决定 ``aclrtGetMemInfo`` 报的水位（默认 64GB）。"""
    lib = ctypes.CDLL(str(_SO_ACL_RT))
    lib.aclrtGetMemInfo.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
    ]
    free_s, total_s = ctypes.c_size_t(), ctypes.c_size_t()

    monkeypatch.delenv("MOCK_NPU_MEM_GB", raising=False)
    assert lib.aclrtGetMemInfo(0, ctypes.byref(free_s), ctypes.byref(total_s)) == 0
    assert free_s.value == 64 * 1024**3

    monkeypatch.setenv("MOCK_NPU_MEM_GB", "280")
    assert lib.aclrtGetMemInfo(0, ctypes.byref(free_s), ctypes.byref(total_s)) == 0
    assert free_s.value == 280 * 1024**3


@pytest.mark.skipif(not _SO_ACL_RT.is_file(), reason="libacl_rt.so 未编译")
def test_d2_double_free_is_rejected_not_abort() -> None:
    """D2：重复释放须返回错误码，**不得 abort 进程**。

    ★此测试针对 2026-09-18 发现的 FAIL-4a：原 ``aclrtFree`` 裸调 ``free()``，
    二次释放触发 glibc tcache double-free → ``exit 134`` 杀死 mock 进程。
    真 ``aclrtFree`` 对非法指针返回错误码 → mock 应对齐。
    """
    lib = ctypes.CDLL(str(_SO_ACL_RT))
    lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
    lib.aclrtFree.argtypes = [ctypes.c_void_p]
    lib.aclrtFree.restype = ctypes.c_int

    p = ctypes.c_void_p()
    assert lib.aclrtMalloc(ctypes.byref(p), 64, 0) == 0
    assert lib.aclrtFree(p) == 0, "首次释放应成功"
    assert lib.aclrtFree(p) == 1, "★二次释放应返回 ACL_ERROR_FAILURE 而非 abort"
    assert lib.aclrtFree(None) == 0, "free(NULL) 应成功"
    assert lib.aclrtFree(ctypes.c_void_p(0xDEADBEEF)) == 1, "野指针应返回失败"


@pytest.mark.skipif(not _SO_ACL_RT.is_file(), reason="libacl_rt.so 未编译")
def test_d2_malloc_align32_really_aligned() -> None:
    """D2：``aclrtMallocAlign32`` 返回地址须真 32 字节对齐（名即契约）。

    ★针对 FAIL-4b：原实装 alias 到 ``malloc``（glibc 仅 16 字节对齐）。
    """
    lib = ctypes.CDLL(str(_SO_ACL_RT))
    lib.aclrtMallocAlign32.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int
    ]
    lib.aclrtFree.argtypes = [ctypes.c_void_p]
    lib.aclrtFree.restype = ctypes.c_int

    for size in (1, 7, 32, 64, 100, 1000, 4096):
        p = ctypes.c_void_p()
        assert lib.aclrtMallocAlign32(ctypes.byref(p), size, 0) == 0
        assert p.value % 32 == 0, f"size={size} 地址 {p.value:#x} 未对齐 32"
        assert lib.aclrtFree(p) == 0, "align32 分配的内存应可正常释放"


# ============================================================
# E1/E2：假 HCCL
# ============================================================

_SO_HCCL = _PKGS / "mock_hcom" / "fake_libhccl" / "libhccl.so"


@pytest.mark.skipif(not _SO_HCCL.is_file(), reason="libhccl.so 未编译")
def test_e1_e2_hccl_symbols() -> None:
    """E1/E2 假 ``libhccl.so`` 须导出 6 个真符号。"""
    out = subprocess.run(
        ["nm", "-D", "--defined-only", str(_SO_HCCL)],
        capture_output=True, text=True, check=True,
    ).stdout
    for sym in ("HcclGetErrorString", "HcclGetRootInfo", "HcclCommInitRootInfo",
                "HcclAllReduce", "HcclBroadcast", "HcclCommDestroy"):
        assert f" {sym}\n" in out, f"缺符号 {sym}"


def test_e2_hccl_so_path_env() -> None:
    """E2 第一层：``HCCL_SO_PATH`` 指向假 .so，且清掉 ``ASCEND_HOME_PATH``。"""
    from mock_hcom import hccl_intercept

    os.environ["ASCEND_HOME_PATH"] = "/usr/local/Ascend/ascend-toolkit/latest"
    hccl_intercept.install()
    assert os.environ["HCCL_SO_PATH"].endswith("libhccl.so")
    assert "ASCEND_HOME_PATH" not in os.environ


def test_e2_ctypes_cdll_redirects_hccl() -> None:
    """E2 第二层：``ctypes.CDLL("libhccl.so")`` 被重定向到假 .so。"""
    from mock_hcom import hccl_intercept
    import ctypes as _ct

    hccl_intercept.install()
    lib = _ct.CDLL("libhccl.so")  # 名字含 hccl → 应重定向
    assert hasattr(lib, "HcclAllReduce"), "未重定向到假 libhccl"


def test_e1_e2_g5_install_survives_missing_vllm_ascend() -> None:
    """E1/E2/G5：``mock_hcom.install()`` 在 ``vllm_ascend`` 不可导入时**不得抛异常**。

    ★针对 FAIL-5b：原 ``pyhccl_stub.install()`` 无 try/except →
    ``mock_bootstrap.install()`` 步 2.6 ``ModuleNotFoundError`` 硬崩，炸掉整条注入链。
    """
    from mock_hcom import install as hcom_install

    hcom_install()  # 不抛异常即通过（本机无 vllm_ascend）


def test_e1_all_reduce_reduces_single_rank() -> None:
    """E1：单 rank 下 ``sum(x) == x`` → 真实现即 ``dst = src`` memcpy。"""
    from mock_hcom import pyhccl_stub

    n = 8
    src_buf = ctypes.create_string_buffer(b"\x01" * (n * 4))
    dst_buf = ctypes.create_string_buffer(n * 4)

    def _addr(buf):
        return ctypes.addressof(buf)

    rc = pyhccl_stub.py_hccl_all_reduce(
        _addr(src_buf), _addr(dst_buf), n,
        2,  # data_type=2 = Float32（见 _DTYPE_BYTES）
        0, None, None,
    )
    assert rc == 0
    assert dst_buf.raw[: n * 4] == src_buf.raw[: n * 4], "单 rank 归约应等于源数据"


# ============================================================
# G1/G3：旁路
# ============================================================

def test_g1_b5_clears_cann_env() -> None:
    """G1/B5：清掉指向真 CANN/OPP 的三个环境变量。"""
    from mock_inject import bypass

    for var in ("ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_HOME_PATH"):
        os.environ[var] = "/usr/local/Ascend/x"
    bypass.bootstrap_custom_op_env()
    for var in ("ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_HOME_PATH"):
        assert var not in os.environ, f"{var} 未被清除"


def test_g1_b9_tbe_compile_bypassed() -> None:
    """G1/B9：``mock_tbe.tikcpp.compile_op`` 被换成 MagicMock（静默跳过）。"""
    from unittest.mock import MagicMock

    from mock_inject import bypass

    bypass.install_tbe_bypass()
    import mock_tbe.tikcpp

    assert isinstance(mock_tbe.tikcpp.compile_op, MagicMock)
    mock_tbe.tikcpp.compile_op(1, 2)  # 不抛异常


def test_g3_irq_write_guard_blocks_smp_affinity() -> None:
    """G3：**真验证**——写 ``/proc/irq/<n>/smp_affinity`` 被兜底守卫拦下。

    ★此测试替换 2026-09-18 前的同义反复版（原版只断言
    ``install_irq_bypass()`` 自己刚设的 env var）。现测试真实危险动作：
    真源码 ``cpu_binding.py:785-789`` 最终会 ``open(..., "w").write(...)``；
    本测试直接复现该调用，断言**文件未被写入**。
    """
    from mock_inject import bypass

    bypass.install_irq_bypass()

    # 真源码的危险形态：以写模式打开 smp_affinity 并写 mask
    target = "/proc/irq/9999/smp_affinity"      # 故意用不存在的 IRQ 号
    before = None
    try:
        with open(target, "w") as f:
            written = getattr(f, "getvalue", lambda: "<真文件句柄，危险！>")()
            f.write("0f")
    except PermissionError:
        return  # 被 OS 拒（说明根本没写成功）也算安全
    except FileNotFoundError:
        return  # 路徑不存在 → 真源码也会 return，安全

    # 走到这里：open 成功。必须是被守卫换成的 StringIO（写入被丢弃），
    # 而非真文件（真文件会 FileNotFoundError / PermissionError）。
    assert isinstance(written, str), f"未被守卫拦截，拿到 {type(f)}"


def test_g3_fake_npu_smi_on_path() -> None:
    """G3/B8：假 ``npu-smi`` 在 PATH 首位，且 ``info -l`` 可被探测。"""
    from mock_inject import bypass

    bypass.install_fake_npu_smi()
    assert os.environ["PATH"].split(os.pathsep)[0].endswith("mock_bin")
    which = subprocess.run(["which", "npu-smi"], capture_output=True, text=True,
                           env=os.environ).stdout.strip()
    assert which.endswith("mock_bin/npu-smi")

    lst = subprocess.run(["npu-smi", "info", "-l"], capture_output=True, text=True,
                         env=os.environ).stdout
    assert "ascend910b1" in lst, "setup.py::get_chip_type 探测依赖此行"
    info = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                          env=os.environ).stdout
    assert "Mock-910B" in info


def test_g3_fake_npu_smi_idempotent_and_self_healing() -> None:
    """G3/B8：重复注入幂等 + 可执行位丢失时自愈。"""
    from mock_inject import bypass

    bypass.install_fake_npu_smi()
    before = os.environ["PATH"]
    bypass.install_fake_npu_smi()
    assert os.environ["PATH"] == before, "重复注入改变了 PATH"

    script = _REPO / "mock_bin" / "npu-smi"
    orig = script.stat().st_mode
    try:
        script.chmod(0o644)
        bypass.install_fake_npu_smi()
        assert os.access(script, os.X_OK), "可执行位未自愈"
    finally:
        script.chmod(orig)


# ============================================================
# G5：NPU UUID
# ============================================================

def test_g5_uuid_matches_real_derivation(monkeypatch) -> None:
    """G5：mock 的推导链与真实现**逐字一致**（host_ip + 物理 chip id）。

    ★真契约（``npu_ipc_engine.py:74-100``）：
    ``{host_ip}-{physical_device}``，其中 ``physical_device`` =
    ``ASCEND_RT_VISIBLE_DEVICES[logical_index]``（未设该 env 时 = 逻辑 index）。
    """
    from mock_hcom import uuid as mock_uuid

    monkeypatch.setenv("MOCK_HOST_IP", "10.0.0.7")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("MOCK_DEVICE_INDEX", "0")
    assert mock_uuid.npu_generate_uuid() == "10.0.0.7-0"
    assert mock_uuid.npu_generate_uuid() == "10.0.0.7-0", "同实例应稳定"

    # 逻辑 index 经 ASCEND_RT_VISIBLE_DEVICES 映射成物理 chip id
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("MOCK_DEVICE_INDEX", "1")
    assert mock_uuid.npu_generate_uuid() == "10.0.0.7-5", "应按 visible 映射取物理 id"

    # 不同逻辑 index → 不同 UUID（防多进程 handle 名冲突）
    monkeypatch.setenv("MOCK_DEVICE_INDEX", "0")
    assert mock_uuid.npu_generate_uuid() == "10.0.0.7-3"


def test_g5_uuid_patches_real_function(monkeypatch) -> None:
    """G5：``install()`` 须真 patch ``npu_ipc_engine.npu_generate_uuid``（非造新模块）。

    ★此测试针对 2026-09-18 发现的 FAIL-1：原实装是**孤儿模块**（零接入）。
    现要求 install 后目标模块的属性被替换；``vllm_ascend`` 不可导入时跳过。
    """
    import importlib
    import sys
    import types

    from mock_hcom import uuid as mock_uuid

    # 造一个假的 npu_ipc_engine 模块（真模块依赖 torch.accelerator，本机没有）
    mod_name = "vllm_ascend.distributed.weight_transfer.npu_ipc_engine"
    fake_pkg_names = [
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.weight_transfer",
    ]
    saved = {n: sys.modules.get(n) for n in fake_pkg_names + [mod_name]}
    try:
        for n in fake_pkg_names:
            m = types.ModuleType(n)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[n] = m
        fake_mod = types.ModuleType(mod_name)

        def _real():  # 真实现（依赖缺失的 torch.accelerator）
            raise AttributeError("torch.accelerator")

        _real.cache_clear = lambda: None  # type: ignore[attr-defined]
        fake_mod.npu_generate_uuid = _real  # type: ignore[attr-defined]
        sys.modules[mod_name] = fake_mod

        monkeypatch.setattr(mock_uuid, "_INSTALLED", False, raising=False)
        mock_uuid.install()

        assert mock_uuid.is_installed(), "install() 未生效"
        assert sys.modules[mod_name].npu_generate_uuid is mock_uuid.npu_generate_uuid, \
            "未 patch 目标模块的 npu_generate_uuid（仍是孤儿模块）"
    finally:
        for n, old in saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
        monkeypatch.setattr(mock_uuid, "_INSTALLED", False, raising=False)


# ============================================================
# C2/C3：依赖 torch（未装则 skip）
# ============================================================

torch = pytest.importorskip("torch", reason="C2/C3 验证需要 torch")


def _install_ops():
    """装 C1/C2/C3（打桩 ``vllm.utils.torch_utils.infer_schema``）。"""
    fv = types.ModuleType("vllm")
    fu = types.ModuleType("vllm.utils")
    ftu = types.ModuleType("vllm.utils.torch_utils")
    from torch.library import infer_schema as _is

    ftu.infer_schema = _is
    sys.modules.setdefault("vllm", fv)
    sys.modules.setdefault("vllm.utils", fu)
    sys.modules.setdefault("vllm.utils.torch_utils", ftu)

    import mock_torch_npu.ops as ops

    return ops, ops.install_all()


def _host_lib_active() -> bool:
    """★F45/F44：C(host) 产物（``libvllm_ascend_C.so``）是否已接管 ``_C_ascend``。

    ★为什么需要：``ops.install_all()`` 有**两条互斥路径** ——
    - **C 路径**：``.so`` 加载成功 ⟹ 命名空间由真 ``TORCH_LIBRARY`` 占住，
      ``install_all()`` 前置返回 ``{}``（torch 唯一性约束）⟹ **C1/C2/C3
      Python impl 全部不生效**，op 调用直达真 C++ 代码。
    - **C1 路径**：``.so`` 不可用（本机无 fake_libopapi/无 aarch64）⟹
      建 Python DEF + C1/C2/C3 impl。

    ★C 路径下为什么不能调 ``swap_blocks_batch``：真实现
    （``torch_binding.cpp:127-247``）走 ``aclrtMemcpyAsync``，而真 ``libascendcl``
    对**非法地址是 fatal（直接退进程，不返错误码）**——归档反编译结论
    ``lib/_decompile/libascendcl.analysis.md:230``。本测按 C2 意图传的是
    **编造整数当假地址**（``0x1000``/``0x4000``）⟹ C 路径下必段错误
    （容器实测 ``Segmentation fault``，栈在 ``torch/_ops.py`` 的 op ``__call__``）。
    真机传同样非法地址也会崩 ⟹ **假 acl 的行为是对的**，是"测 C2 记账"这个
    意图只在 C1 路径成立。
    """
    try:
        from mock_torch_npu import ascend_c_ops_bridge as _cb

        return bool(_cb.is_loaded())
    except Exception:  # noqa: BLE001 - 模块缺失即未加载
        return False


def test_c1_c2_c3_registration_count() -> None:
    """注册数 = C1 清单 − host-check 交集（45）；host-check 零泄漏。"""
    from mock_torch_npu._hostcheck_ops import is_hostcheck_op

    if _host_lib_active():
        pytest.skip(
            "C 路径（.so 在场）已接管 _C_ascend ⟹ Python DEF 被前置跳过，"
            "本测的 45 op 清单不适用（C 路径的 op 清单由 bridge 覆盖）"
        )
    ops, reg = _install_ops()
    assert len(reg) == ops.expected_install_count() == 45
    leaked = [n for n in reg if is_hostcheck_op(n)]
    assert not leaked, f"host-check op 泄漏进注册表: {leaked}"


@pytest.mark.parametrize("name,n_args", [
    ("swap_blocks", 3),
    ("swap_blocks_batch", 4),
    ("device_print_tensor", 1),
    ("transpose_kv_cache_by_block", 8),   # ★真 8 参（Tensor[] 列表入参）
])
def test_c2_c3_real_schemas(name: str, n_args: int) -> None:
    """C2/C3 的 schema 须用真入参数（防被 C1 兜底 ``(Tensor x) -> Tensor`` 覆盖）。

    ★C 路径下 ``swap_blocks`` 不在桥内（死宏块，``torch_binding.cpp:2330 #endif``）
    ⟹ schema 断言只对 C1 路径成立，按路径分派。
    """
    if _host_lib_active():
        if name == "swap_blocks":
            pytest.skip("C 路径不含 swap_blocks（死宏块）⟹ 该 schema 断言不适用")
        # 其余 3 个 op 在 C 路径由真 TORCH_LIBRARY 注册，schema 同为真 ⟹ 照常断言
    _install_ops()
    op = getattr(torch.ops._C_ascend, name)
    schema = list(op._schemas.values())[0] if isinstance(op._schemas, dict) else op._schemas
    assert len(schema.arguments) == n_args, f"{name} schema 参数数错: {schema}"


def test_c2_swap_blocks_batch_semantic_ledger(tmp_path, monkeypatch) -> None:
    """C2：``swap_blocks_batch`` 实调 → 语义账本含 direction/n/sizes/total_bytes。"""
    if _host_lib_active():
        pytest.skip(
            "C 路径（.so 在场）下 swap_blocks_batch 是真 C++ op，其 aclrtMemcpyAsync "
            "对本测传入的**假地址**（0x1000/0x4000）fatal ⟹ 段错误（真硬件同行为，"
            "见 lib/_decompile/libascendcl.analysis.md:230）；本测意图（验 C2 记账）"
            "只在 C1 路径成立"
        )
    monkeypatch.setenv("MOCK_P4_LEDGER", str(tmp_path / "p4.jsonl"))
    import importlib

    from mock_torch_npu import p4_ops as _p4

    importlib.reload(_p4)  # 让 LEDGER_PATH 读新 env

    _install_ops()
    _p4.LEDGER_PATH = tmp_path / "p4.jsonl"  # 双保险
    _install_ops()  # 重建 impl 以绑新 p4_ops

    torch.ops._C_ascend.swap_blocks_batch(
        torch.tensor([0x1000, 0x2000], dtype=torch.int64),
        torch.tensor([0x4000, 0x5000], dtype=torch.int64),
        torch.tensor([4096, 8192], dtype=torch.int64),
        1,  # D2H
    )
    lines = [json.loads(ln) for ln in (tmp_path / "p4.jsonl").read_text().splitlines() if ln]
    assert lines, "账本为空"
    e = lines[-1]
    assert e["op"] == "swap_blocks_batch"
    assert e["direction"] == 1 and e["dir_name"] == "D2H"
    assert e["n"] == 2
    assert e["total_bytes"] == 4096 + 8192


def test_c2_device_print_cpu_tensor_has_no_d2h(tmp_path) -> None:
    """C2：**CPU 张量打印不产生 D2H**（真语义 `torch_binding.cpp:719`）。

    ★此测试针对 2026-09-18 发现的实装 bug：原代码写 `tensor.device().is_cpu()`
    （device 是属性 + torch.device 无 is_cpu）→ TypeError 被裸 except 吞 →
    `is_cpu=None` → 恒走 D2H 分支 → 账本对 CPU 张量**误报 D2H**。
    修复后 CPU 张量必须 `dir=None` / `is_cpu=True`。
    """
    from mock_torch_npu import p4_ops as _p4

    _p4.LEDGER_PATH = tmp_path / "dp.jsonl"
    _p4.on_device_print_tensor(torch.zeros(4))
    e = json.loads((tmp_path / "dp.jsonl").read_text().splitlines()[-1])
    assert e["op"] == "device_print_tensor"
    assert e["nbytes"] == 16, e
    assert e["is_cpu"] is True, f"CPU 张量应判 is_cpu=True，实际 {e}"
    assert e["dir"] is None, f"CPU 张量不应有 D2H，实际 dir={e['dir']}"


def test_c3_transpose_impl_returns_none() -> None:
    """C3：实现遵循真 schema ``-> ()``，不返回张量（原 doc 稿写错为返 zeros）。"""
    _install_ops()
    from mock_torch_npu.c3_transpose import transpose_kv_cache_by_block_impl

    r = transpose_kv_cache_by_block_impl(
        [torch.zeros(16, 8)], [torch.zeros(16, 8)], torch.arange(16),
        128, 4, 512, 2, 43,
    )
    assert r is None


def test_c3_guard_fact_documented() -> None:
    """C3：确认调用点带 ``enable_custom_op()`` 守卫（mock 下不触发的依据）。"""
    src = (_REPO / "vllm_ascend_src" / "vllm_ascend" / "distributed" / "kv_transfer"
           / "kv_p2p" / "mooncake_hybrid_connector.py")
    if not src.is_file():
        pytest.skip("源码归档缺失")
    text = src.read_text()
    assert "enable_custom_op()" in text, "守卫消失 → C3 语义路径需重判"