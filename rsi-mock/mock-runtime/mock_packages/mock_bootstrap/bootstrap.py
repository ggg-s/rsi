"""mock_bootstrap: 按序注入 8 层 mock（对齐 doc 37 §1 A1 的 2.1~2.8）。

必须在任何 ``import torch_npu`` / ``import vllm_ascend`` 之前调用 :func:`install`。
"""

from __future__ import annotations

import os
import sys

from mock_bootstrap._generated_modules import ensure_build_generated_modules

_INSTALLED = False  # 幂等保护：torch_npu 只允许全局初始化一次（platform.py:278）


def install(watermark_gb: float | None = None, *, strict: bool = True) -> None:
    """按序注入 mock 层。

    Args:
        watermark_gb: mock 显存水位（GB）。★**传 ``None``（默认）时读环境变量
            ``MOCK_NPU_MEM_GB``**（缺省 64）——这是 **K2 模型热插拔**的关键：故意不再用
            硬编码 64.0，否则 `install()` 裸调用会**静默忽略** `MOCK_NPU_MEM_GB`
            （2026-09-19 实测踩坑：`MOCK_NPU_MEM_GB=320 python -c "import mock_bootstrap;
            mock_bootstrap.install()"` 水位仍是 64）。显式传数则以此为准。
        strict: 为 True 时，若 ``torch_npu`` 已在 ``sys.modules`` 则报错；
            为 False 时仅告警（用于已部分注入的场景重入）。

    Raises:
        RuntimeError: 若 ``strict=True`` 且 ``torch_npu`` 已被导入（说明 install 太晚）。
    """
    global _INSTALLED
    if _INSTALLED:
        return

    # 0. 构建期生成模块兜底（结构规则）：干净源码导出里通常没有
    #    `vllm_ascend/_build_info.py`（setup.py 生成）。必须在任何平台导入前补齐，
    #    否则 `vllm_ascend.utils` 的 `from vllm_ascend import _build_info` 直接失败。
    #    真实文件存在时不做任何事；不落盘、不覆盖。
    generated = ensure_build_generated_modules()
    if generated:
        print(f"[mock_bootstrap] 生成模块兜底：{', '.join(generated)}")

    if watermark_gb is None:
        watermark_gb = float(os.environ.get("MOCK_NPU_MEM_GB", "64"))
    if "torch_npu" in sys.modules:
        msg = (
            "mock_bootstrap.install() 必须在 import torch_npu 之前调用；"
            "当前 sys.modules 已含 torch_npu（真模块或旧 stub），请检查启动顺序"
        )
        if strict:
            raise RuntimeError(msg)
        print(f"[mock_bootstrap] WARN: {msg}")

    # 2.1 最先：塞 torch_npu stub（不依赖真 torch）
    from mock_torch_npu import install as install_torch_npu_stub

    install_torch_npu_stub(watermark_gb)

    # 2.1b ★B9b（2026-10-10 v0.30 适配）：塞 fla_npu stub（纯模块骨架，不依赖 torch）。
    #   为什么必须**早于**任何 import vllm_ascend：v0.30 的 worker 初始化经
    #   `patch/worker/__init__.py:39` → `ops/gdn.py:23` **模块级无条件**
    #   `from fla_npu.ops.ascendc import ...`，而 fla_npu（AscendC 内核包）
    #   本环境与 199 全部容器均未安装 ⟹ 不 stub 即 ModuleNotFoundError、
    #   EngineCore 起不来。DSV4 不触达 gdn/kda ⟹ stub（MagicMock）语义安全。
    #   详见 mock_fla_npu/__init__.py。
    from mock_fla_npu import install as install_fla_npu_stub

    install_fla_npu_stub()

    # 2.2 此时才允许 import torch
    import torch  # noqa: E402

    # 2.3 注入 torch.npu.* 运行时 API（需真 torch 对象）
    from mock_torch_npu import patch_torch

    patch_torch(torch, watermark_gb)

    # 2.3b ★F19（2026-09-20）：优先加载**真 vllm-ascend C++ host 逻辑 + CPU 双 key**
    #   （`mock_packages/vllm_ascend_C_meta/` 的产物），它覆盖**全部 56 个**
    #   `_C_ascend` op（含 C1 跳过的 30 个 host-check op —— DSV4 前向每层必经的
    #   `npu_hc_pre_v2` 就在其中）。
    #
    #   ★**与 C1 互斥**（容器实测会 terminate）：产物内含真源码的
    #   `TORCH_LIBRARY(_C_ascend, ops)`，与 C1 的
    #   `torch.library.Library("_C_ascend", "DEF")` 冲突（torch 规定同一
    #   namespace 只能有一个 TORCH_LIBRARY）⟹ 加载成功则**跳过 C1**。
    #   产物缺失（本机未编译 / 无 torch_npu 头文件）⟹ 回落 C1 的 45 op 兜底。
    _c_loaded = False
    try:
        from mock_torch_npu import ascend_c_ops_bridge as _cb

        _c_loaded = _cb.install()
        if _c_loaded:
            print(
                f"[mock_bootstrap] C(host) 已加载：{_cb.loaded_path()}"
                f"（{_cb.op_count()} 个 _C_ascend op，含 host-check 族）"
            )
        else:
            print(f"[mock_bootstrap] C(host) 未加载，回落 C1：{_cb.last_error()}")
    except Exception as exc:  # noqa: BLE001 - 桥自身异常 ⟹ 回落 C1
        print(f"[mock_bootstrap] WARN: C(host) 桥异常，回落 C1：{exc}")

    # 2.3d ★B11（2026-10-10 v0.30 适配）：把包内 C 扩展
    #   `vllm_ascend.vllm_ascend_C`（+ meta_registration）预注册为无害 stub。
    #   ★为什么必须**早于**任何 import vllm_ascend：v0.30 惰性 import 该扩展时，
    #   我们的 v0.30 树无此 .so ⟹ Python 经 editable finder 回落到**镜像 v0.23
    #   的 .so**，其 NEEDED 真 CANN libruntime.so ⟹ dlopen 后因缺 libascend_hal
    #   import 失败 ⟹ Python 回滚 dlclose 整组库 ⟹ glibc TLS slotinfo 作废 ⟹
    #   后续 ProcessGroupGloo 起线程触发 `dl-tls.c:618` 断言硬崩
    #   （`Engine core initialization failed`）。_C_ascend 全部 op 已由 2.3b 的桥
    #   注册 ⟹ stub 让该 import 成无害空操作。详见 mock_vllm_ascend_ext/__init__.py。
    from mock_vllm_ascend_ext import install as install_ascend_ext_stub

    install_ascend_ext_stub()

    # 2.3c C1：注册 torch.ops._C_ascend.*（兜底，**仅当** C(host) 未加载时执行）
    #   infer_schema 来自 vllm.utils.torch_utils；若 vllm 尚未装（如本机静态验证）
    #   则跳过并告警——C1 在容器内（vllm 已 drip install）必然生效。
    if not _c_loaded:
        try:
            from mock_torch_npu import ops as _ops

            _registered = _ops.install_all()
            if not _registered:
                print("[mock_bootstrap] WARN: C1 未注册任何 _C_ascend op")
        except ImportError as exc:
            print(f"[mock_bootstrap] WARN: C1 跳过（vllm 未装？）：{exc}")

    # 2.4 acl.rt
    from mock_acl import install as install_acl

    install_acl()

    # 2.5 mooncake 遮蔽
    #   ★MOCK_USE_REAL_MOONCAKE=1（mooncake_l1 layer2）：跳过遮蔽 ⟹ vllm worker 真
    #   import 真实 mooncake（_mc_build/skb_install 前置 PYTHONPATH）；真硬件层由
    #   start_common.sh 的 fake_libascend_hal/LD_PRELOAD 接管（无 CANN/无 RDMA
    #   ⟹ 自动降级 tcp 本地回环跨进程传 KV）。
    #   ★MOCK_USE_ASC_DIRECT=1（mooncake_l1 batch3）：同跳过遮蔽 ⟹ 真实 mooncake
    #   **Ascend 直传面**（AscendDirectTransport + adxl）经 skb_install_asc 前置；
    #   硬件触达面由 `_cann_fake/lib64` 的 fake 库（libascendcl+libllm_datadist+
    #   libmetadef+libascend_hal + MOCK_ASCEND_FAKE_NPU probe 伪装）接管。
    #   ★MOCK_MOONCAKE_REAL_ENGINE_ONLY=1（2026-11-04 #574）：**只放开 engine**，
    #   store 继续 mock。为什么（真跑实测）：`ascend_store` 的 backend 在
    #   `pool_worker.py:247` 执行 `from mooncake.store import ReplicateConfig`，
    #   会 dlopen `libmooncake_store.so` —— 该库（原版，md5 与备份一致）引用
    #   `aclrtMemExportToShareableHandleV2`，而 fake libascendcl 不导出该符号
    #   ⟹ 必然 ImportError ⟹ 整个 Worker 起不来。而 KV 直传面走的是
    #   `mooncake.engine`，两者是不同模块 ⟹ 只放开 engine 即可采到 C++ 覆盖，
    #   不必让 store 也去撞真库。
    if os.environ.get("MOCK_MOONCAKE_REAL_ENGINE_ONLY"):
        from mock_mooncake import install as install_mooncake

        install_mooncake(real_engine=True)
    elif not (
        os.environ.get("MOCK_USE_REAL_MOONCAKE")
        or os.environ.get("MOCK_USE_ASC_DIRECT")
    ):
        from mock_mooncake import install as install_mooncake

        install_mooncake()

    # 2.5b ★B17（2026-10-10 v0.30 适配）：遮蔽 `memfabric_hybrid`（昇腾 MemFabric 传输库）。
    #   为什么必须**早于**任何 import vllm_ascend：v0.30 的 worker 初始化经
    #   `worker.py:94` / `worker/model_runner_v1.py:163` **模块级** import
    #   `sparse_kv_offload_manager`，后者 `:11-15` **模块级**
    #   `from memfabric_hybrid import offload`。真包 import 会 dlopen
    #   `memfabric_hybrid/lib/*.so` + `_pymf_*` C 扩展，NEEDED 真 CANN 的
    #   `libopapi_transformer.so` → `libnnopbase.so`，后者要 38+ 个 `acl*` 符号
    #   而 fake libascendcl 只导出 8 个 ⟹ **fatal symbol lookup error** ⟹ dlopen
    #   失败 ⟹ glibc 回滚 dlclose ⟹ TLS slotinfo 作废 ⟹ 随后
    #   `KVCacheSendingThread.start()` 的 pthread_create 触发 `dl-tls.c:618`
    #   断言硬崩（`Inconsistency detected by ld.so`）。后者被
    #   `contextlib.suppress(Exception)` 包住但兜不住 C 层 TLS 破坏。
    #   DSV4 不触达 SFA 稀疏 offload ⟹ stub（MagicMock 承接）语义安全。
    #   详见 mock_memfabric/__init__.py。
    from mock_memfabric import install as install_memfabric

    install_memfabric()

    # 2.6 HCCL 三层（★顺序：stub 先建函数 → ledger 再包装它 → pg 最后）
    from mock_hcom import (
        install_dist_backend,
        install_ledger,
        install_pg_hccl,
        install_pyhccl_stub,
    )

    install_pyhccl_stub()
    install_ledger()
    install_pg_hccl()
    # 2.6b F6：补 torch.distributed.is_hccl_available（真 torch_npu 本该注入）
    #   ★缺则 `netloader_pg.py:25` 模块级 from-import 直接 ImportError
    install_dist_backend()

    # 2.7 故障注入层的**旁路部分**（tbe 编译短路 / IRQ 短路 / 假 npu-smi /
    #   自定义算子 env 清理）。★这几项不是加严能力，而是 mock 能在无 CANN
    #   环境下启动的**必要适配**（缺则 vllm 起不来）⟹ 无条件装，不归 hardening。
    from mock_inject import install_bypass as install_inject_bypass

    install_inject_bypass()

    # 2.8 注入框架（故障注入的编排层）——**加严能力**，默认不装。
    #   与 2.7 的 bypass 是两回事：bypass 让 mock 起得来，这里只是把注入用的
    #   env 契约登记下来（未设 MOCK_INJECT_* 时零行为）。
    if os.environ.get("MOCK_HARDENING", "0") == "1":
        from mock_inject import install_faults as install_inject_faults

        install_inject_faults()

    # 2.9 加严校验层（独立仓 hardening）——**默认不装**，反向依赖。
    #   ★依赖方向：hardening → mock，不是 mock → hardening。mock 仓不知道加严层
    #   的存在，这里只是「如果旁边装了 hardening，就顺手把它接上」。
    #   加严层自己会探测并注册观测点（attach.attach_mock），再把校验器挂到
    #   mock 的扩展点上；没有 hardening 包时静默跳过，mock 功能不受影响。
    if os.environ.get("MOCK_HARDENING", "0") == "1":
        try:
            from hardening import attach as _hardening_attach
            from hardening import install as _hardening_install
        except ImportError:
            pass  # 未装 hardening 仓：纯 mock 运行，属正常配置
        else:
            _hardening_attach.attach_mock()
            _hardening_install()

    _INSTALLED = True


def is_installed() -> bool:
    """返回 mock 是否已完成注入（供测试断言幂等性）。"""
    return _INSTALLED


def _reset_for_tests() -> None:
    """仅供单元测试复位幂等标志（生产路径禁用）。"""
    global _INSTALLED
    _INSTALLED = False


def _autoload_from_env() -> None:
    """若环境变量要求，则按环境配置自动注入（sitecustomize 调用）。"""
    if os.environ.get("MOCK_AUTOLOAD", "0") == "1":
        install(float(os.environ.get("MOCK_NPU_MEM_GB", "64")))