"""mock_torch_npu: torch_npu 模块 stub + torch.npu 运行时注入（B1-B4）。

由 ``mock_bootstrap.install()`` 分两步调用：
- :func:`install`（步 2.1，**在 torch 之前**）：塞 ``sys.modules['torch_npu']``
- :func:`patch_torch`（步 2.3，torch 就绪后）：注入 ``torch.npu.*``
"""

from __future__ import annotations

import sys
from typing import Any

from . import memory_watermark as mem
from ._symbols import C_ASCEND_OPS, TORCH_NPU_ATTR_SYMBOLS, TORCH_NPU_SYMBOLS
from .module_stub import install as _install_stub

__all__ = [
    "install",
    "patch_torch",
    "C_ASCEND_OPS",
    "TORCH_NPU_ATTR_SYMBOLS",
    "TORCH_NPU_SYMBOLS",
    "mem",
]


def install(watermark_gb: float = 64.0) -> None:
    """B1：装 ``torch_npu`` 模块 stub（必须在 ``import torch`` 之前）。

    Args:
        watermark_gb: 显存水位（GB），透传 B4。
    """
    mem.configure(watermark_gb)
    _install_stub(watermark_gb)


def patch_torch(torch_mod: Any, watermark_gb: float = 64.0) -> None:
    """B2/B3/B4：向真 ``torch`` 注入 ``torch.npu`` 命名空间。

    Args:
        torch_mod: 真 ``torch`` 模块对象。
        watermark_gb: 显存水位（GB）。
    """
    from . import module_stub

    # ★共用 module_stub 已建的 ns 单例：保证 `torch.npu is torch_npu.npu`
    #   （真实 torch_npu 里两者是同一对象；`vllm_ascend` 有 20+ 处写
    #   `torch_npu.npu.*`，另有大量 `torch.npu.*` ⟹ 不能是两个 ns）。
    ns = module_stub.get_npu_namespace(watermark_gb)

    # 补 module_stub 阶段无法取的 bfloat16（那时 torch 可能还没进 sys.modules）
    tn = sys.modules.get("torch_npu")
    if tn is not None and getattr(tn, "bfloat16", None) is None:
        tn.bfloat16 = getattr(torch_mod, "bfloat16", None)

    # ★B8（2026-10-10 v0.30 适配）：补 v0.30 新引用的 dtype 常量。
    #   真源码 `vllm_ascend/quantization/utils.py:37` 引用
    #   `torch_npu.float4_e2m1fn_x2` / `torch_npu.hifloat8`（在
    #   `QUANT_DTYPES` 元组里做 **身份比较**，如 `input_dtype in QUANT_DTYPES`）
    #   ⟹ 取不到即 import 期 `AttributeError`，P/D 进程起不来。
    #   ★这些常量在本负载里只当**身份令牌**用（不做数值运算）⟹ 用真
    #   `torch.dtype` 对象即可满足 `in` 比较；只有 `hifloat8` 在 torch 2.10
    #   无同名对应，用 `float8_e4m3fn`（同为 8-bit 浮点）顶。
    #   ★必须在 `patch_torch`（torch 已就绪）补，不能在 `module_stub`
    #   （那时 `import torch` 还没发生，取不到 torch.dtype）。
    if tn is not None:
        for _dn in ("float4_e2m1fn_x2", "float8_e8m0fnu"):
            if not hasattr(tn, _dn):
                setattr(tn, _dn, getattr(torch_mod, _dn, None))
        if not hasattr(tn, "hifloat8"):
            tn.hifloat8 = getattr(
                torch_mod, "float8_e4m3fn", getattr(torch_mod, "uint8", None))

    torch_mod.npu = ns
    torch_mod.npu.Format = ns.Format

    # ★B2 关键一步（doc27 §2.1.1 / doc31 §129）：把 PrivateUse1 后端改名为 "npu"。
    #   不做这步，torch 侧仍是 "privateuseone"（`torch._C._get_privateuse1_backend_name()`），
    #   上层 `str(t.device)` 会得到 "privateuseone:0" 而非 "npu:0"，
    #   所有按 "npu" 字符串比较 device 的代码（DSV4 里大量存在）会走错分支。
    #   ★注意：本步只改**名字**。真正造 `device="npu"` 张量还需注册 PrivateUse1
    #   后端的分配/存取钩子（`torch.npu` 模块的 `_*` 私有接口），属阶段 3 工作；
    #   在那之前 mock 内张量仍是 CPU 张量（dispatch key = CPU）。
    try:
        torch_mod.utils.rename_privateuse1_backend("npu")
    except (RuntimeError, AttributeError):
        pass  # 已改名（重复 patch）或 torch 版本不支持

    # ★阶段 3 / A2（解 R1/R2 头号阻塞项）：注册 PrivateUse1 后端挂钩 ——
    #   ① 在 PrivateUse1 上注册 ``aten::empty.memory_format`` → ``torch.empty(4, device="npu")``
    #      不再抛 ``ModuleNotFoundError: torch.npu`` / ``PyTorch is not linked...``；
    #   ② 45 个 _C_ascend op 走 ``register_dual_key``（PrivateUse1 贴真 + CPU 可调）。
    #   必须**在 rename 之后**（前提是 torch 已认 "npu" 这个 device 名）。
    from . import npu_backend

    npu_backend.install()

    # ★阶段 3 / R4：补 ``torch.accelerator`` 最小面（torch 2.6+ API，本机 2.5.1 无）。
    #   真 ``npu_generate_uuid``（npu_ipc_engine.py:74）依赖
    #   ``torch.accelerator.current_device_index()``；不补则真函数调用即 AttributeError。
    from . import accelerator_shim

    accelerator_shim.install()

    # ★阶段 7 / F10：mock triton ascend 后端的设备属性探测。
    #   真路径要现编 `npu_utils` C 扩展（链 libtorch_npu.so）⟹ 无真 NPU driver 必挂，
    #   且**无 env 开关**（不同于 F7 的 TRITON_ASCEND_ARCH）。详见 triton_driver 文档。
    from . import triton_driver

    triton_driver.install()

    # ★阶段 7 / F41：triton kernel 的 **CPU 等价接管**。
    #   真链路：`block_table.py:165` `_compute_slot_mapping_kernel[(n,)](...)`
    #   → triton ascend 后端**编译期**要 CANN 工具链（`ASCEND_HOME_PATH`）
    #   ⟹ 容器按决议不装 CANN ⟹ `OSError: ASCEND_HOME_PATH is not set`。
    #   ★该 kernel 是**纯索引地址推导**（无 AI 算力），属"与硬件无关的 host
    #   侧计算" ⟹ CPU 等价实现语义完全对齐（判据详见 triton_cpu_kernels 文档）。
    from . import triton_cpu_kernels

    triton_cpu_kernels.install()

    # ★阶段 7 / F14：``cpuinfo.get_cpu_info()`` 默认 fork 探测子进程，而 vllm
    #   worker 进程已接管自己的 stdout ⟹ 子进程 stdout 与 vllm 日志交织 ⟹
    #   `json.loads` 抛 JSONDecodeError ⟹ vllm 判 worker 初始化失败、引擎
    #   shutdown（**daemon 线程异常也是致命的**）。改为同进程直调。
    from . import cpuinfo_shim

    cpuinfo_shim.install()

    # ★阶段 7 / F15（主人 2026-09-20 裁定 A）：权重「零拷贝」开关。
    #   v2 写满方案 ⟹ MoE `expert_data.copy_(loaded_weight)` 真搬 ~516GB
    #   ⟹ 启动卡住 30+ 分钟 + 挤占 199 生产内存。开关打开时**只在权重加载
    #   调用栈**里短路该 copy（shape/dtype/**调用次数**全不变）。
    #   ★KV cache 路径不受影响（主人要求 KV 真申请+真搬）。
    #   默认**关闭**（MOCK_FAST_WEIGHT_LOAD 未设）⟹ 真搬路径仍可跑。
    from . import weight_fastload

    weight_fastload.install()

    # ★层 3（根治机制，2026-10-12）：大操作 watchdog（被动探测）。
    #   层 1/2 是**主动拦截**（靠判据覆盖已知形态）；本层是**被动探测**——
    #   不预判任何名字，只观测「单次操作真分配字节数」超阈（默认 1 GiB）即落盘
    #   JSONL 账本（`MOCK_BIGOP_LEDGER`，**不 raise**）。任何层 1/2 漏掉的
    #   "新形态大真做"（如未来 vllm 升级引入的另一种权重物化 API）**必被捕获**，
    #   供 E2E 门③（账本非空 ⟹ FAIL）自动报警。
    #   阈值经 `MOCK_BIGOP_THRESH_BYTES`（默认 1 GiB；<=0 关闭）。
    from . import big_op_watchdog

    big_op_watchdog.install()

    # ★阶段 7 / F18（2026-09-20）：补 ``vllm::*`` 自定义算子的 **CPU dispatch key**。
    #   `vllm_ascend/ops/register_custom_ops.py` 用
    #   `direct_register_custom_op(..., dispatch_key="PrivateUse1")` 注册 10 个
    #   `torch.ops.vllm.*`；mock 张量落 CPU ⟹ 缺 CPU 键必
    #   ``NotImplementedError: Could not run 'vllm::maybe_pad_and_reduce' with
    #   arguments from the 'CPU' backend``（容器内实测）。
    #   ★必须在 vllm-ascend 模块 import **之前**包装（消费方 `from ... import`
    #   复制了函数对象）⟹ 放在本序列靠后但仍在 bootstrap 的 vllm 加载前。
    from . import vllm_custom_ops

    vllm_custom_ops.install()

    # ★阶段 7 / F20（2026-09-20）：给 ``torch_npu.npu_*`` 算子补**返回契约**。
    #   54 符号批量 stub 一律 MagicMock，而 ``MagicMock.__iter__`` 返回空迭代器
    #   ⟹ 任何 ``a, b = torch_npu.npu_xxx(...)`` 解包都抛
    #   ``ValueError: not enough values to unpack (expected N, got 0)``
    #   （DSV4 前向首撞点 = ``vllm_ascend/ops/layernorm.py:82`` 的 ``npu_rms_norm``）。
    #   ★必须在 vllm-ascend import **之前**装（真源码多处 `import torch_npu`
    #   是每方法内 import，但 `deepseek_v4.py:33` 是模块级 —— 属性在**调用时**
    #   才解析，故时序要求宽松；仍按"尽早"原则放此）。
    from . import npu_op_contracts

    npu_op_contracts.install()

    import os as _os
    if _os.environ.get("MOCK_VLLM_030_COMPAT") == "1":
        from . import aten_shim

        aten_shim.install(torch_mod)