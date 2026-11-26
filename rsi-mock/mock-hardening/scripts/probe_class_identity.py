"""类身份判定：`AscendSimpleCPUOffloadConnector.worker_handler` 运行时用的类
是否 = 探针包装的 `SimpleCPUOffloadNPUWorker` 类对象（排除"同名不同对象"）。

用法（容器内）：
    MOCK_AUTOLOAD=1 MOCK_OFFLOAD_EXEC_PROBE=1 PYTHONPATH=/mock_910b/mock_packages \
        python3 /mock_910b/scripts/probe_class_identity.py
"""

import os
import sys

os.environ["MOCK_OFFLOAD_EXEC_PROBE"] = "1"

import sitecustomize  # noqa: E402,F401  触发探针装载（与真跑同入口）

# 1) 探针包装的类
from vllm_ascend.simple_kv_offload.worker import (  # noqa: E402
    SimpleCPUOffloadNPUWorker as W,
)
print("wrapped class:", W, "id=", id(W), "module=", W.__module__)
print("  file=", sys.modules[W.__module__].__file__)
print("  bind=", W.bind_connector_metadata)
print("  gf=", W.get_finished)
print("  wrapped_flag=", getattr(W, "_exec_probe_wrapped", False))

# 2) connector 模块 import 的那个类（connector 就是用它构造 worker_handler）
import vllm_ascend.distributed.kv_transfer.kv_pool.simple_cpu_offload.simple_cpu_offload_connector as cmod  # noqa: E402
print("connector module file:", cmod.__file__)
W2 = getattr(cmod, "SimpleCPUOffloadNPUWorker", None)
print("connector's SimpleCPUOffloadNPUWorker:", W2, "id=", id(W2))
print("SAME class object as wrapped?", id(W2) == id(W))

# 3) 该模块里所有 worker 类名相同的对象（找"同名不同对象"）
import vllm_ascend.simple_kv_offload.worker as wm  # noqa: E402
print("worker module file:", wm.__file__)
print("wm.SimpleCPUOffloadNPUWorker id:", id(wm.SimpleCPUOffloadNPUWorker))

# 4) sys.modules 里有无重复的 vllm_ascend 包
dup = [k for k in sys.modules if k.startswith("vllm_ascend.simple_kv_offload")]
print("sys.modules simple_kv_offload entries:", dup)
sys.stdout.flush()
