"""华为昇腾 910B 后端（当前唯一实现，也是新后端的参考样板）。

本模块**不重写装配逻辑** —— 实际的 monkey-patch 序列在
:func:`mock_bootstrap.bootstrap.install` 里（那是一条经过大量实测调校的顺序，
不宜为了抽象而打散）。这里做的是三件事：

1. **声明**本后端提供了哪些能力、由哪些模块承载（供自检与文档）；
2. **如实披露**已知限制；
3. 为将来「多后端共存」留下 ``install`` 入口 —— 现在委托给 bootstrap。

新增后端时照本文件写一份 ``<vendor>.py``，能力声明按实际情况填，
**未提供的能力就留空**，不要为了好看全填上。
"""

from __future__ import annotations

from .base import BackendInfo

INFO = BackendInfo(
    name="ascend",
    vendor="Huawei Ascend 910B",
    description=(
        "把昇腾 NPU 算子、ACL 运行时、HCCL 集合通信、HBM 显存、"
        "npu-smi 设备查询、Ascend 直传面替换为 CPU 等价实现。"
        "调用次数/shape/dtype/顺序保持不变，vllm 业务代码零修改。"
    ),
    provides={
        "operators": [
            "mock_torch_npu.ops",
            "mock_torch_npu.vllm_custom_ops",
            "mock_torch_npu._hostcheck_ops",
            "mock_fla_npu",
            "fake_libopapi",
        ],
        "memory": [
            "mock_torch_npu.memory_watermark",
            "mock_torch_npu.npu_backend",
            "fake_libascend_hal",
        ],
        "comm": [
            "mock_hcom",
            "mock_torch_npu.npu_runtime",
            "fake_libtorch_npu",
        ],
        "ipc": [
            "mock_mooncake",
            "mock_memfabric",
            "fake_cann_toolkit",
        ],
        "device_query": [
            "mock_torch_npu.cpuinfo_shim",
            "mock_bin/npu-smi",
        ],
        "runtime_objects": [
            "mock_torch_npu.npu_runtime",
            "mock_torch_npu.graph_capture",
        ],
        "custom_ops": [
            "mock_vllm_ascend_ext",
            "mock_torch_npu.ascend_c_ops_bridge",
            "mock_torch_npu.ascend_c_atb_schemas",
            "fake_libacl_rt",
            "fake_libascendcl",
        ],
        "weight_loading": [
            "mock_torch_npu.weight_fastload",
            "mock_torch_npu.weight_gen",
            "mock_torch_npu.weight_shapes",
        ],
    },
    limits=(
        "算子返回值数值与真机不一致（只保证 shape/dtype/调用次数）",
        "不做性能模拟，耗时不代表真机",
        "只覆盖 vllm-ascend 0.23 触发的算子面，换版本需重扫结构性入口",
        "mooncake 的 Ascend 直传面只覆盖 adxl/llm_datadist 的接口面，不模拟真实 DMA",
    ),
)


class AscendBackend:
    """昇腾后端。``install`` 委托给 :mod:`mock_bootstrap`。"""

    @property
    def info(self) -> BackendInfo:
        return INFO

    def install(self, *, watermark_gb: float | None = None, strict: bool = True) -> None:
        # 延迟导入：避免 import 阶段就把 mock 层装进去
        from mock_bootstrap import bootstrap

        bootstrap.install(watermark_gb, strict=strict)


BACKEND = AscendBackend()


def get_backend() -> AscendBackend:
    """工厂函数（注册表按 ``module:attr`` 形式引用）。"""
    return BACKEND


__all__ = ["INFO", "AscendBackend", "BACKEND", "get_backend"]
