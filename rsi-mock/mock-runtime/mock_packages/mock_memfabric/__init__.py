"""``memfabric_hybrid`` 模块 stub（v0.30 适配 B17）。

## 为什么需要（2026-10-10，容器内 LD_DEBUG 实测）

v0.30 的 vllm-ascend 在 **worker 初始化**时经 ``worker.py:94`` 与
``worker/model_runner_v1.py:163`` **模块级** import
``vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager``，
后者在 ``:11-15`` **模块级**执行::

    with contextlib.suppress(Exception):
        from memfabric_hybrid import offload  # type: ignore

``memfabric_hybrid`` 是昇腾的 MemFabric 传输库（真包 ``memfabric_hybrid-1.2.0``）。
其导入会 dlopen ``memfabric_hybrid/lib/libmf_smem.so`` + ``libmf_hybm_core.so``
+ ``_pymf_transfer/_pymf_hybrid/_pymf_acc_offload`` C 扩展，这些扩展 NEEDED
**真 CANN 的** ``libopapi_transformer.so`` → ``libnnopbase.so``；``libnnopbase``
导入 ``aclmdlRICaptureGetInfo`` 等 38+ 个 ``acl*`` 符号，而 mock 的 fake
``libascendcl.so`` 只导出 8 个 ⟹ **fatal symbol lookup error** ⟹ dlopen 失败
⟹ glibc 回滚 dlclose 整组库 ⟹ TLS slotinfo 作废 ⟹ 随后
``KVCacheSendingThread.start()``（``mooncake_hybrid_connector.py:1866`` 之后）
的 ``pthread_create`` 触发 ``dl-tls.c:618`` 断言硬崩
（``Inconsistency detected by ld.so`` + ``Engine core initialization failed``）。

**决定性证据**（容器 P worker ``LD_DEBUG=libs``）：崩溃前最后一个动作是
``calling init: .../memfabric_hybrid/_pymf_acc_offload...so`` →
``find library=libopapi_transformer.so`` → ``find library=libnnopbase.so`` →
``libnnopbase.so: error: symbol lookup error: undefined symbol:
aclmdlRICaptureGetInfo (fatal)``；且 P 进程内 ``mooncake/engine.so`` /
``ascend_transport.so`` **零命中**（mooncake 遮蔽有效），崩溃与 mooncake 无关。

## 为什么可以 stub（对齐方案 B / 硬件边界 mock）

真源码的 import 形态有 **3 处**（v0.30 全树 grep）：

- ``sparse_kv_offload_manager.py:15`` → ``offload``（**唯一的模块级 import**，
  被所有 worker 无条件执行 —— 即崩溃入口）
- ``memfabric_transfer_engine.py:147`` → ``TransDataOpType``（SFA RD2H 用，函数内延迟）
- ``memfabric_transfer_engine.py:163`` → ``TransferEngine`` / ``set_conf_store_tls``
  / ``set_log_level``（SFA RD2H 用，函数内延迟）

``memfabric_hybrid`` 提供的全是 **SFA（packed-sfa-main-cache）稀疏 KV offload 的
传输引擎**，只在 ``SparseKVOffloadConfig.enabled``（opt-in，默认 False）时使用；
**DSV4（本 mock 唯一目标）不触达**（DSV4 走 MLA + DSA indexer + CPU offload 的
MooncakeHybrid 通路，非 SFA 稀疏 offload）。因此这些符号在 mock 下
**只需存在**（import 期不报错），返回值交给 ``MagicMock`` 承接 —— 与
``mock_fla_npu``（``fla_npu``）、``mock_torch_npu`` 的 54 符号 stub 同一手法
（硬件内核/传输引擎调用点是 mock 边界）。

## 命名与形态

``from memfabric_hybrid import offload`` ⟹ 解释器在 ``sys.modules`` 查
``memfabric_hybrid`` 全名 ⟹ 造真 ModuleType 并注册该键（MagicMock 属性链不
参与 import 系统）。``TransDataOpType`` 的 ``SDMA/DEVICE_RDMA/DEVICE_URMA``
用真值字符串枚举承接（若上游读取该属性则语义无害）。
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

# ★从真源码（v0.30 vllm_ascend/distributed/kv_transfer/...）grep 出的**全部**
#   被导入符号。少一个 ⟹ 该处的 `from memfabric_hybrid import ...` 抛
#   ImportError（SFA 路径）或 AttributeError。
_MEMFABRIC_SYMBOLS = (
    "offload",            # sparse_kv_offload_manager.py:15（模块级，崩溃入口）
    "TransDataOpType",    # memfabric_transfer_engine.py:147
    "TransferEngine",     # memfabric_transfer_engine.py:163
    "set_conf_store_tls",  # memfabric_transfer_engine.py:163
    "set_log_level",      # memfabric_transfer_engine.py:163
)


def _spec(name: str) -> ModuleSpec:
    """构造最小 ModuleSpec（让 importlib 认为该模块有 spec）。"""
    return ModuleSpec(name, loader=None)


def _make_transdata_op_type() -> Any:
    """``TransDataOpType`` 枚举承接：真值是 sdma/device_rdma/device_urma 三档协议。

    ``memfabric_transfer_engine.py:145-158`` 把配置字符串映射到该枚举成员。
    mock 下用字符串常量承接（DSV4 不触达该映射）——若上游读取则语义无害。
    """
    return MagicMock(
        name="memfabric_hybrid.TransDataOpType",
        SDMA="sdma",
        DEVICE_RDMA="device_rdma",
        DEVICE_URMA="device_urma",
    )


def install() -> None:
    """注册 ``memfabric_hybrid`` 到 ``sys.modules``（幂等）。

    ★必须在任何 ``import vllm_ascend``（尤其 worker 初始化）**之前**调用。
    mock 侧在 ``bootstrap.install()`` 的 2.5b 步（mooncake 遮蔽之后）装入 ——
    本函数不依赖 torch，纯模块骨架。
    """
    if "memfabric_hybrid" in sys.modules and getattr(
        sys.modules["memfabric_hybrid"], "_mock_memfabric", False
    ):
        return  # 已装（幂等）

    memfabric = ModuleType("memfabric_hybrid")
    memfabric.__spec__ = _spec("memfabric_hybrid")
    memfabric._mock_memfabric = True  # type: ignore[attr-defined]  # 幂等标记

    for sym in _MEMFABRIC_SYMBOLS:
        setattr(memfabric, sym, MagicMock(name=f"memfabric_hybrid.{sym}"))
    # 用无副作用的字符串枚举覆盖 TransDataOpType（MagicMock 亦可，此处更贴真语义）
    memfabric.TransDataOpType = _make_transdata_op_type()  # type: ignore[attr-defined]

    sys.modules["memfabric_hybrid"] = memfabric


def get_module() -> Any:
    """返回已装的 ``memfabric_hybrid`` 模块（未装则报错）。"""
    if "memfabric_hybrid" not in sys.modules:
        raise RuntimeError(
            "memfabric_hybrid stub 未安装；请先调用 mock_memfabric.install()"
        )
    return sys.modules["memfabric_hybrid"]
