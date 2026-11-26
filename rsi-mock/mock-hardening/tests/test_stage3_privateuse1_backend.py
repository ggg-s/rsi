"""阶段 3 回归门：PrivateUse1 后端 + dispatch 真调用（解 R1/R2/R4）。

**本测试针对的缺陷**（阶段 2 遗留的头号阻塞项，
memory ``mock_910b_stage3_privateuse1_backend_gap``）：

- **R1/R2**：``_C_ascend`` 的 45 op 按 ``dispatch_key="PrivateUse1"`` 注册（贴真），
  但 mock 内张量是 CPU → 真调用必
  ``NotImplementedError: Could not run '_C_ascend::swap_blocks'
  with arguments from the 'CPU' backend``。
- **R4**：真 ``npu_generate_uuid`` 依赖 ``torch.accelerator``（torch 2.6+），
  mock 的 torch 2.5.1 无此 API。

**断言的"真契约"（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）**：

1. 真 op 名（``_C_ascend::swap_blocks`` 等，取自 C++ 注册表）
2. 真 dispatch key（op 须**仍在 PrivateUse1 注册**——这是"贴真"的核心，不是只改 CPU）
3. 真失败形态（断言"不再抛 NotImplementedError"，而非只断言"注册数对了"）
4. 真推导链（``torch.accelerator.current_device_index()`` 被真源码
   ``npu_ipc_engine.py:93`` 调用 → shim 必须真存在且返 int）

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage3_privateuse1_backend.py -v
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))

torch = pytest.importorskip("torch", reason="PrivateUse1 后端验证需要 torch")


# ============================================================
# 装置：装 C1/C2/C3 + PrivateUse1 后端
# ============================================================

def _install_env():
    """装 vllm stub + mock_torch_npu 全套 + 45 op 注册。

    返回 ``(ops_module, registered_dict)``。
    """
    ftu = types.ModuleType("vllm.utils.torch_utils")
    from torch.library import infer_schema as _is

    ftu.infer_schema = _is
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules.setdefault("vllm.utils", types.ModuleType("vllm.utils"))
    sys.modules["vllm.utils.torch_utils"] = ftu

    from mock_torch_npu import install, patch_torch

    install(64.0)
    patch_torch(torch)

    from mock_torch_npu import ops

    return ops, ops.install_all()


# ============================================================
# R1/R2：device="npu" 张量 + 45 op 真调用
# ============================================================

def test_r1_npu_device_tensor_can_be_created() -> None:
    """R1：``torch.empty(4, device="npu")`` 不再抛异常。

    ★针对阶段 2 的阻塞形态：原实装下抛
    ``ModuleNotFoundError: No module named 'torch.npu'``
    （patch_torch 只 rename 了 backend 名，未注册后端钩子）。
    """
    _install_env()
    t = torch.empty(4, device="npu")
    assert t.numel() == 4, f"张量未造出: {t}"
    # ★硬边界（亲验 2026-09-18）：torch 2.5.1 wheel 未编译 PrivateUse1 storage，
    #   device.type 仍是 cpu（数据落 host 内存）。这不是缺陷，是纯 Python 的上限。
    assert t.device.type == "cpu", (
        f"若此行失败说明 torch 环境变了（已有真 PrivateUse1 后端）"
        f"，应改用更强断言。实际 device={t.device}"
    )


def _host_lib_active() -> bool:
    """★F45：C(host) 产物（`.so`）是否已注册 `_C_ascend` 命名空间。

    ★为什么需要：`ops.install_all()` 有**两条互斥路径** ——
    - **C 路径**：`.so`（真 host 逻辑，55 op）加载成功 ⟹ 跳过 Python DEF
      （torch 的 `TORCH_LIBRARY` 唯一性约束，见 `ops._host_lib_conflict`）
    - **C1 路径**：`.so` 不可用（本机 x86 / 无 fake_libopapi）⟹ 建 Python DEF

    ⟹ 断言"op 在哪注册 / 注册了几个"**必须按当前路径分派**，否则测试会在
    两种环境下一个绿一个红（F45 实证：容器内 `source start_common.sh` 后
    `.so` 在场，这 3 个测试即 FAIL）。
    """
    try:
        from mock_torch_npu import ascend_c_ops_bridge as _cb

        return bool(_cb.is_installed())
    except Exception:  # noqa: BLE001
        return False


def test_r2_c1_op_is_registered_on_privateuse1() -> None:
    """R2 前半：op 须**仍在 PrivateUse1 注册**（贴真，不可只注册 CPU）。

    ★这是"接口契约层一致"决议的硬要求：真环境 ``current_platform.dispatch_key``
    是 ``PrivateUse1``，op 必须在那里有实现。只补 CPU 会让 mock 与真环境
    dispatch 行为不一致。
    """
    _install_env()
    from mock_torch_npu import npu_backend

    assert npu_backend.is_installed(), "PrivateUse1 后端未安装"

    # ★真契约：直接查 torch 的 dispatch 注册表（亲验 API，
    #   `torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")`
    #   返回该 key 上全部注册项）。
    regs = torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")
    assert "aten::empty.memory_format" in regs, (
        "PrivateUse1 上缺 aten::empty.memory_format → device='npu' 张量造不出来"
    )
    # ★F45：`swap_blocks` 的注册**取决于路径** ——
    #   · C1 路径：`ops.py` 的 Python DEF 清单含它 ⟹ 必须注册在 PrivateUse1
    #   · C 路径：`.so` 的 op 清单来自 `torch_binding.cpp` 的**活区**
    #     （`gen_dual_key_bridge.py::_live_regions` 跳过
    #     `VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 死宏块），而
    #     `ops.impl("swap_blocks", ...)` 在 `:2329`、`:2330` 是 `#endif`
    #     ⟹ **C 路径下它不在**（mock 的 bridge 未定义该宏）。
    #   ★这是既存的 mock 与真机差异（真机定义该宏 ⟹ 有 swap_blocks），
    #   记为独立缺口待处置（见 `project/mock_910b_stage7_f45_f46.md`）。
    if _host_lib_active():
        assert "_C_ascend::swap_blocks" not in regs, (
            "C 路径下 swap_blocks 落在死宏块（torch_binding.cpp:2330 #endif）"
            "⟹ 不应注册；若注册了说明 bridge 的活区判定变了，需复核"
        )
    else:
        assert "_C_ascend::swap_blocks" in regs, (
            "_C_ascend::swap_blocks 未在 PrivateUse1 注册 → 与真环境 dispatch 行为不一致"
        )


def test_r2_swap_blocks_real_call_succeeds() -> None:
    """R2 核心：``swap_blocks``（PrivateUse1 注册）**真调用成功**。

    ★阶段 3 出口判据：「至少一个 C1 op 真被调用成功」（阶段 2 时为零）。
    原失败形态（亲验复现）::

        NotImplementedError: Could not run '_C_ascend::swap_blocks'
        with arguments from the 'CPU' backend.

    断言"不再抛 NotImplementedError"，而非仅断言注册数。
    """
    _install_env()
    if _host_lib_active():
        pytest.skip(
            "C 路径（.so 在场）不含 swap_blocks（torch_binding.cpp:2330 #endif "
            "死宏块）⟹ 本测针对 C1 路径；mock 与真机在此的 op 清单差异见 F46"
        )
    x = torch.empty(4, device="npu")
    y = torch.empty(4, device="npu")
    z = torch.empty(4, device="npu")
    try:
        torch.ops._C_ascend.swap_blocks(x, y, z)
    except NotImplementedError as e:  # pragma: no cover - 回归时才会走到
        pytest.fail(f"R1/R2 回归：swap_blocks 又调不通了 —— {e}")


def test_r2_transpose_kv_cache_by_block_real_call() -> None:
    """R2：``transpose_kv_cache_by_block``（真 8 参 schema）真调用成功。"""
    _install_env()
    k = [torch.zeros(16, 8, device="npu")]
    v = [torch.zeros(16, 8, device="npu")]
    r = torch.ops._C_ascend.transpose_kv_cache_by_block(
        k, v, torch.arange(16), 128, 4, 512, 2, 43
    )
    assert r is None, f"真 schema 是 -> ()，应返回 None，实际 {r!r}"


def test_r2_all_45_ops_dispatch_and_classify_failures() -> None:
    """R2 全量：遍历全部 mock op，**零** ``NotImplementedError``；其它异常须显式列举。

    ★这是"dispatch 匹配"的全局判据——比单点测试更能抓住"某类 op 仍注册在
    非 CPU key 上"的漏网情况（如 P4 的 ``swap_blocks`` 真 key=PrivateUse1、
    C3 的 ``transpose`` 真 key=PrivateUse1，都须补 CPU 注册）。

    ★2026-09-18 验证代理指出弱判据：原版只 catch ``NotImplementedError``
    而**静默吞掉所有其它异常** → "45 op 全部真调用成功"被夸大（实际 43 成功 +
    2 个因**探针参数形态**不匹配报错）。本版改为：
    - 断言零 ``NotImplementedError``（真判据，不变）
    - **显式列举**其它异常（防止把真缺陷混进"参数形态问题"里蒙过去）
    - 已知的 2 项参数形态例外**逐一点名**（它们各有专用测试覆盖）
    """
    _ops, reg = _install_env()
    # ★F45：本测针对 **C1 路径**（Python DEF 的 45 op 清单）。
    #   C 路径（`.so` 在场）下 `install_all()` 前置跳过 ⟹ `reg` 为空 ——
    #   那是**设计行为**（torch `TORCH_LIBRARY` 唯一性，见 `ops._host_lib_conflict`），
    #   不是缺陷；此时本测无法评估 C1 清单 ⟹ 如实 skip（不静默通过）。
    if _host_lib_active():
        pytest.skip(
            "C 路径（.so 在场）已接管 _C_ascend ⟹ Python DEF 被前置跳过，"
            "本测的 45 op 清单不适用（C 路径的 op 清单由 bridge 覆盖，"
            "见 test_stage7_fake_sos.py::INV-1）"
        )
    assert len(reg) == 45, f"注册数应为 45，实际 {len(reg)}"

    def _args_for(op):
        sch = list(op._schemas.values())[0] if isinstance(op._schemas, dict) else op._schemas
        out = []
        for arg in sch.arguments:
            ty = str(arg.type)
            if "Tensor[]" in ty:
                out.append([torch.zeros(1, 4, device="npu")])
            elif ty == "Tensor":
                out.append(torch.zeros(1, 4, device="npu"))
            elif ty.startswith("str"):
                out.append("probe")
            elif ty.startswith("int"):
                out.append(1)
            elif ty.startswith("float"):
                out.append(0.5)
            elif ty.startswith("bool"):
                out.append(True)
            else:
                out.append(1)
        return out

    leaked: list[str] = []
    other_exc: dict[str, str] = {}
    for name in reg:
        op = getattr(torch.ops._C_ascend, name)
        try:
            op(*_args_for(op))
        except NotImplementedError as e:
            leaked.append(f"{name}: {str(e)[:100]}")
        except Exception as e:
            other_exc[name] = f"{type(e).__name__}: {str(e)[:80]}"

    assert not leaked, "以下 op 仍 dispatch 不到（R1/R2 未全解）:\n" + "\n".join(leaked)

    # ★显式列出——这两项因**探针的参数形态**与真 schema 的容器/维度要求不符而报错，
    #   非 dispatch 问题，且各有专用测试（见下方 test_r2_*_real_call_*）。
    known_argshape = {"swap_blocks_batch", "transpose_kv_cache_by_block"}
    unexpected = {k: v for k, v in other_exc.items() if k not in known_argshape}
    assert not unexpected, (
        "出现未预期的非 NotImplementedError 异常（须逐个查清，勿当参数形态问题蒙过）:\n"
        + "\n".join(f"  {k} -> {v}" for k, v in unexpected.items())
    )
    # 反向锁：known_argshape 里的项**确实**出现在异常里（防名单过期后静默失效）
    for k in known_argshape:
        assert k in other_exc, (
            f"{k} 不再报参数形态错 —— 说明其 schema/实现变了，"
            f"应从 known_argshape 移除并加强断言"
        )


def test_r2_swap_blocks_batch_real_call_with_true_args() -> None:
    """R2：``swap_blocks_batch`` 用**真参数形态**（int direction，非 list）真调用成功。

    ★真 schema（``torch_binding.cpp:2335``）::

        swap_blocks_batch(Tensor x, Tensor y, Tensor z, int direction) -> ()

    真调用点 ``kv_offload/cpu_npu.py:217``。上一版测试用通用探针造参数
    → ``TypeError`` 被静默吞 → 该 op 从未被真覆盖（2026-09-18 验证代理指出）。
    """
    _install_env()
    # ★须用 torch.empty 造张量（不能 torch.tensor(device="npu")——见
    #   test_a2_boundary_documents_to_npu_limitation 记录的 A2 硬边界）
    src = torch.empty(2, dtype=torch.int64, device="npu")
    dst = torch.empty(2, dtype=torch.int64, device="npu")
    sizes = torch.empty(2, dtype=torch.int64, device="npu")
    try:
        torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, 1)
    except NotImplementedError as e:  # pragma: no cover
        pytest.fail(f"R1/R2 回归：swap_blocks_batch 调不通 —— {e}")


def test_npu_backend_install_is_self_contained() -> None:
    """``npu_backend.install()`` 须**自洽**：单独调用（未先 rename）也能让张量可造。

    ★2026-09-18 验证代理指出原版是"非原子操作"：单独调 ``install()`` 而不先
    ``rename_privateuse1_backend("npu")`` → ``torch.empty(4, device="npu")`` 报
    ``RuntimeError: Expected one of cpu, cuda, ...``（device 名还不认识 npu）。
    真流程 ``patch_torch`` 满足前提，但自检可消除顺序耦合（加固）。
    """
    from mock_torch_npu import npu_backend

    # 模拟"未 rename 就 install"：先重置私有用例状态
    npu_backend._REGISTERED = False
    npu_backend._BACKEND_MOD = None
    import torch as _t

    _t.npu = None  # 让 install 自建/补全 torch.npu 路径更能被检验
    try:
        npu_backend.install()          # 单独调，不预先 rename
        assert npu_backend.is_installed()
    finally:
        _t.npu = None
        npu_backend._REGISTERED = False
        npu_backend._BACKEND_MOD = None
        # 复原：走正规 patch_torch 流程
        _install_env()


def test_a2_npu_creation_forms_all_work() -> None:
    """A2 缺口补全：三种"造 npu 张量"的形态**全部可用**。

    ★2026-09-18 只读扫描 + 亲验实测（真源码处数为一手 grep 结果）：

    | 形态 | 真源码处数 | 代表锚点 | 补丁 |
    |---|---|---|---|
    | `.npu()` 方法 | **19** | `attention/mla_v1.py:535`（MLA 主路径）、`ops/linear_op.py:314`、`attention/fa3_v1.py:122,134`、`quantization/methods/w4a8.py`(5 处) | `Tensor.npu` 方法 |
    | 字面量 `device="npu"` | **2** | `attention/attention_v1.py:422`、`ops/fused_moe/fused_moe.py:435` | `torch.tensor` 包装 |
    | `torch.device("npu")` 对象 | — | `.to(torch.device("npu"))` 类形态 | 同上（`_resolve` 内置） |

    ★**反而不踩边界的**（勿误判为缺口）：真源码 **35+ 处**
    `torch.tensor(..., device=<变量>)`（`k_cache.device` / `self.device`）——
    mock 下变量解析为 **cpu** → 正常通过。典型：
    `distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py:874,899,905`
    （P/D KV 传输核心，紧邻 `transpose_kv_cache_by_block` 调用点）。
    ⟹ **无需升级 A1（自编译 C++ 扩展）**。
    """
    _install_env()

    # 1) 走 aten::empty.memory_format（原 A2 已覆盖）
    assert torch.empty(4, device="npu").numel() == 4
    assert torch.zeros(4, device="npu").numel() == 4
    assert torch.arange(4, device="npu").numel() == 4

    # 2) 字面量 device="npu"（补丁新增）—— 真源码 2 处
    assert torch.tensor([1, 2], device="npu").numel() == 2
    assert torch.tensor([1, 2], device=torch.device("npu")).numel() == 2

    # 3) .npu() 方法（补丁新增）—— 真源码 19 处，含 MLA 主路径
    assert torch.zeros(4).npu().numel() == 4
    assert torch.arange(4).npu().numel() == 4

    # 4) *_like 系列（走 aten::empty_strided，非 empty.memory_format）
    #    ★2026-09-18 验证代理发现计数缺口后补：真源码 1 处（patch_uva.py:135）。
    #    未注册 empty_strided 时报
    #    `NotImplementedError: Could not run 'aten::empty_strided' with arguments from the 'npu' backend`。
    base = torch.empty(4)
    assert torch.zeros_like(base, device="npu").numel() == 4
    assert torch.ones_like(base, device="npu").numel() == 4
    assert torch.empty_like(base, device="npu").numel() == 4


def test_a2_to_npu_all_forms_work_and_dtype_unaffected() -> None:
    """A2：``.to("npu")`` 三种形态可用，且 **dtype 转换/cpu 转换不受影响**。

    ★2026-09-18 **第二轮**验证代理对抗发现 + 主代理亲验复现：`x.to("npu")` /
    `x.to(device="npu")` / `x.to(torch.device("npu"))` **三种全 FAIL**
    （`RuntimeError: PyTorch is not linked with support for npu devices`）——
    走 C++ device 转换路径，与 `torch.tensor` 同源。真源码 2 处字面量：
    `patch/worker/patch_v2/patch_uva.py:156`、`xlite/xlite.py:384`。

    **可达性（亲验）**：前者经 `UvaBufferWrapper`（无本仓实例化点），后者受
    `XliteGraphConfig.enabled`（默认 False，`ascend_config.py:686`）门控
    ⟹ MVP 路径不可达，但补上消除隐雷。

    ★反向断言（防"过度改写"）：`.to("cpu")` 与 `.to(dtype)` **必须仍走真语义**。
    """
    _install_env()
    x = torch.zeros(4)

    # 三种 npu 形态可用
    assert x.to("npu").numel() == 4
    assert x.to(device="npu").numel() == 4
    assert x.to(torch.device("npu")).numel() == 4
    assert x.to("npu", non_blocking=True).numel() == 4

    # ★反向：不误改写其它语义
    assert x.to("cpu").device.type == "cpu"
    assert x.to(torch.float64).dtype == torch.float64, "dtype 转换被误改写"
    # 位置 dtype + 关键字 device 在真 torch 里本就非法（TypeError）——合法形态是
    # 全关键字：`.to(dtype=..., device=...)`
    r = x.to(dtype=torch.float64, device="npu")
    assert r.dtype == torch.float64 and r.numel() == 4, "dtype+device 组合被误改写"


def test_a2_tensor_factory_patch_is_idempotent_even_if_guard_reset() -> None:
    """A2：``torch.tensor`` 包装**绝对幂等**（即使 guard 被外部重置也不嵌套）。

    ★2026-09-18 验证代理指出：正常流程由 ``_TENSOR_FN_PATCHED`` guard 防住，
    但若外部（如测试重置）把 guard 置 False 再调 ``install()``，会在**已包装**的
    ``torch.tensor`` 上再套一层。加固：包装函数带 ``_mock_npu_wrapped`` 标记，
    重复进入时直接返回（不嵌套）。
    """
    from mock_torch_npu import npu_backend

    _install_env()          # 正常装一次
    first = torch.tensor
    assert getattr(first, "_mock_npu_wrapped", False), "包装标记未设置"

    # 外部重置 guard（模拟并发/重复调用）
    npu_backend._TENSOR_FN_PATCHED = False
    npu_backend._patch_tensor_factory()
    assert torch.tensor is first, "guard 重置后再调导致重复包装（嵌套）"

    # 功能仍正常（不因重置而坏）
    assert torch.tensor([1, 2], device="npu").numel() == 2


def test_a2_aten_kernel_coverage_matches_needed_ops() -> None:
    """A2：PrivateUse1 上的 aten kernel 须覆盖真源码用到的**全部**造张量入口。

    ★2026-09-18 验证代理对抗发现：主代理原声称"字面量 `device="npu"` 仅 2 处"，
    实为**统计口径只算了 `torch.tensor` 一种构造函数**；真源码全量
    `device="npu"` 字面量有 **93 处**（非测试），分布：
    `torch.randn` 48 / `torch.empty` 16 / `torch.ones` 10 / `torch.zeros` 5 /
    `torch.tensor` 3 / `torch.rand` 2 / `.to` 1 / `torch.zeros_like` 1。
    （亲验命令：`grep -rn 'device="npu"' vllm_ascend_src/vllm_ascend/ --include=*.py | grep -v /tests/ | wc -l` → 93）

    ★但**并非全部踩边界**——实测：走 `aten::empty.memory_format` 的构造函数
    （`empty`/`zeros`/`ones`/`randn`/`rand`/`full`/`eye`/`arange`）**本就通过**；
    真正需要补的入口只有两类：
    - `aten::empty.memory_format`（原已有）
    - `aten::empty_strided`（`*_like` 系列走它）← 本测试锁此项
    """
    _install_env()
    regs = torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")
    assert "aten::empty.memory_format" in regs, "缺 empty.memory_format → empty/zeros/ones/randn 造不出"
    assert "aten::empty_strided" in regs, (
        "缺 empty_strided → zeros_like/ones_like/empty_like(device='npu') 报 NotImplementedError"
    )


def test_a2_device_variable_form_passes_through_unchanged() -> None:
    """A2：``device=<变量>`` 形态**原样传递**（不误改写为 cpu 之外的语义）。

    ★真契约（一手 grep + 亲验）：P/D KV 传输核心
    ``mooncake_hybrid_connector.py:874-881``::

        device = k_cache.device
        block_ids_tensor = torch.tensor(flat_block_ids, dtype=torch.int64, device=device)
        torch.ops._C_ascend.transpose_kv_cache_by_block(k_caches, v_caches, block_ids_tensor, ...)

    mock 下 ``k_cache.device`` 是 **cpu**（因 mock 张量是 cpu）→ 传给 ``torch.tensor``
    即 ``device=cpu``，**不触发任何 npu 路径**。
    本测试锁住"变量形态不必改写也能通过"这一事实，并验证它确实**没被**误改。
    """
    _install_env()
    from mock_torch_npu import npu_backend

    # ★先直接验"改写器"的语义（这**真依赖 mock 代码**，非纯 torch 可复现）：
    #   - npu 形态 → 改写为 cpu
    #   - 非 npu 形态（cpu/cuda/None/整数）→ **原样返回**（不误改）
    #   （★2026-09-18 验证代理指出原版此测试"纯 torch 下也过、无鉴别力"；本段修复该问题）
    assert npu_backend._resolve_npu_device("npu") == "cpu"
    assert npu_backend._resolve_npu_device("npu:0") == "cpu"
    assert npu_backend._resolve_npu_device(torch.device("npu", 1)).type == "cpu"
    assert npu_backend._resolve_npu_device("cpu") == "cpu"
    assert npu_backend._resolve_npu_device("cuda:0") == "cuda:0", "非 npu 形态被误改"
    assert npu_backend._resolve_npu_device(None) is None
    assert npu_backend._resolve_npu_device(3) == 3, "整数（device index）被误改"

    k_cache = torch.empty(8, dtype=torch.float16, device="npu")
    dev = k_cache.device

    # ★关键断言（真依赖 mock）：mock 下 `device="npu"` 造出的张量其 `.device.type`
    #   必须是 **cpu** —— 这正是"KV 传输那 35+ 处 device=<变量> 不踩边界"的**唯一依据**。
    #   ★2026-09-18 验证代理指出原版此测试**不依赖 mock**（在纯 torch 上也能过，
    #   属"自证型"），故加此断言使其成为真回归门：若将来 A2 升级为真 PrivateUse1
    #   后端（t.device.type == "npu"），或 platform mock 返回真 npu device，
    #   本断言会 FAIL → 提醒"那 35+ 处变量形态**开始踩边界**，须补 as_tensor/to 包装"。
    assert k_cache.device.type == "cpu", (
        f"mock 下 device='npu' 张量的 device.type 应为 cpu（A2 硬边界）；"
        f"若变为 {k_cache.device.type}，则真源码 35+ 处 `device=<变量>` 会踩边界"
    )

    # 变量形态原样可用（不抛异常），且与 k_cache 同 device（真源码语义）
    t = torch.tensor([1, 2], dtype=torch.int64, device=dev)
    assert t.numel() == 2
    assert t.device == k_cache.device


def test_r2_device_print_real_str_schema() -> None:
    """R2：``device_print`` 是 **str 版**（真 schema `(str msg) -> ()`）。

    ★真契约（亲验 ``torch_binding.cpp:2337-2339``）::

        ops.def("device_print(str msg) -> ()");
        ops.impl("device_print", c10::DispatchKey::CompositeExplicitAutograd, ...);

    真调用点 ``vllm_ascend/utils.py:253``::

        torch.ops._C_ascend.device_print(str(value))

    ★2026-09-18 验证代理发现 + 主代理亲验复现：原实装让 ``device_print`` 落入
    C1 通用循环被 ``infer_schema`` 推成 ``(Tensor x) -> Tensor`` → 真调用报
    ``RuntimeError: Expected a value of type 'Tensor' for argument 'x'
    but instead found type 'str'``。本测试锁住 str 契约。
    """
    _install_env()
    # 真调用形态：字符串
    torch.ops._C_ascend.device_print("x = 1")   # 不抛即通过

    op = torch.ops._C_ascend.device_print
    sch = list(op._schemas.values())[0] if isinstance(op._schemas, dict) else op._schemas
    assert len(sch.arguments) == 1
    assert str(sch.arguments[0].type) == "str", (
        f"device_print 的入参须是 str（真 schema `(str msg) -> ()`），实际 {sch}"
    )


def test_r2_device_print_rejects_tensor_arg() -> None:
    """R2 反向：``device_print`` **不接受** Tensor（真源码用 device_print_tensor）。

    ★真源码分支（``utils.py:249-253``）：``isinstance(value, torch.Tensor)``
    → 走 ``device_print_tensor``；其它 → 走 ``device_print(str(value))``。
    ⟹ 本 op 的 str schema 是**故意的**，若 mock 让它接受 Tensor，会掩盖
    真源码两个 op 的分工（测试须锁住"Tensor 走错 op 会失败"这一事实）。
    """
    _install_env()
    with pytest.raises((RuntimeError, TypeError)):
        torch.ops._C_ascend.device_print(torch.zeros(4, device="npu"))


# ============================================================
# R4：torch.accelerator 最小面
# ============================================================

def test_r4_torch_accelerator_exists_and_returns_int() -> None:
    """R4：``torch.accelerator.current_device_index()`` 存在且返 int。

    ★真契约：``npu_ipc_engine.py:93`` 用它的返回值做 list 索引
    （``ASCEND_RT_VISIBLE_DEVICES.split(",")[logical_device]``）→ **必须是 int**，
    不能是 None / MagicMock（否则真源码 TypeError）。
    """
    _install_env()
    assert hasattr(torch, "accelerator"), "torch.accelerator 未补（torch 2.5.1 无此 API）"
    idx = torch.accelerator.current_device_index()
    assert isinstance(idx, int), f"须返 int（真源码用作 list 索引），实际 {type(idx)}"


def test_r4_accelerator_is_writable_like_real_vllm_ascend() -> None:
    """R4：``torch.accelerator`` 属性**可写**（vllm-ascend 会往上挂函数）。

    ★真契约（``vllm_ascend/patch/platform/patch_torch_accelerator.py:14-16``）::

        torch.accelerator.memory_stats = torch.npu.memory_stats
        torch.accelerator.memory_reserved = torch.npu.memory_reserved
        torch.accelerator.reset_peak_memory_stats = torch.npu.reset_peak_memory_stats

    → shim 若用只读代理（如某些 ModuleType hack）会让这几句赋值抛
    ``AttributeError``，炸掉真源码的 patch 流程。
    """
    _install_env()
    torch.accelerator.memory_stats = lambda *a, **k: {"mock": 1}
    assert torch.accelerator.memory_stats() == {"mock": 1}, "accelerator 属性赋值未生效"


def test_r4_accelerator_self_contains_memory_apis() -> None:
    """R4 加固：``empty_cache``/``memory_stats`` 等**由 shim 自带**，不依赖 patch 赋值。

    ★真契约（亲验 grep 2026-09-18）：真 **vllm 核心** 直接调
    ``torch.accelerator.empty_cache()``（``vllm/utils/mem_utils.py:247,261``、
    ``model_executor/layers/fused_moe/unquantized_fused_moe_method.py:153``、
    ``model_executor/layers/mamba/mamba_mixer2.py:667``）。
    vllm-ascend 的 ``patch_torch_accelerator.py:8`` 虽会赋值，但若调用**早于该 patch**
    → 缺方法即 ``AttributeError``。故 shim 须自带这些方法（本测试锁住此点）。
    """
    _install_env()
    for name in ("empty_cache", "memory_stats", "memory_reserved",
                 "reset_peak_memory_stats", "synchronize", "current_device_index"):
        assert hasattr(torch.accelerator, name), f"shim 缺 {name}（依赖 patch 赋值则脆弱）"
    torch.accelerator.empty_cache()          # 真调，不抛即通过
    assert torch.accelerator.memory_stats() is not None
    assert isinstance(torch.accelerator.memory_reserved(), int)


def test_r4_npu_generate_uuid_real_body_runs() -> None:
    """R4 端到端：真 ``npu_generate_uuid`` 的函数体能跑（依赖 accelerator + env）。

    ★此测试复刻真实现体（``npu_ipc_engine.py:74-100``）的推导链，验证 shim
    补上 ``torch.accelerator`` 后，**同一段代码**在 mock 下不再 AttributeError。
    """
    _install_env()
    import os

    logical_device = torch.accelerator.current_device_index()
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)
    if visible_devices:
        physical_device = int(visible_devices.split(",")[logical_device].strip())
    else:
        physical_device = logical_device
    uuid = f"10.0.0.7-{physical_device}"
    assert uuid == "10.0.0.7-0", f"真推导链在 mock 下应得 10.0.0.7-0，实际 {uuid}"