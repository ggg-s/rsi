"""探针生效性验证：确认 SimpleCPUOffloadNPUWorker.bind_connector_metadata
到底是真方法还是探针包装。用法（容器内）：

    MOCK_OFFLOAD_EXEC_PROBE=1 PYTHONPATH=/mock_910b/mock_packages \
        python3 /mock_910b/scripts/verify_probe_binding.py
"""

import os
import sys

os.environ["MOCK_OFFLOAD_EXEC_PROBE"] = "1"
os.environ.setdefault("MOCK_OFFLOAD_EXEC_PROBE_LOG", "/mock_910b/offload_exec_probe.log")

# 触发 sitecustomize 装载（与真跑同入口）
try:
    import sitecustomize  # noqa: F401
except Exception as exc:  # noqa: BLE001
    print("import sitecustomize failed:", type(exc).__name__, exc)

from vllm_ascend.simple_kv_offload.worker import (  # noqa: E402
    SimpleCPUOffloadNPUWorker,
)

print("class:", SimpleCPUOffloadNPUWorker)
print("bind_connector_metadata:", SimpleCPUOffloadNPUWorker.bind_connector_metadata)
print("  qualname:", getattr(
    SimpleCPUOffloadNPUWorker.bind_connector_metadata, "__qualname__", "?"))
print("  module:", getattr(
    SimpleCPUOffloadNPUWorker.bind_connector_metadata, "__module__", "?"))
print("get_finished:", SimpleCPUOffloadNPUWorker.get_finished)
print("  qualname:", getattr(
    SimpleCPUOffloadNPUWorker.get_finished, "__qualname__", "?"))

wrapped = getattr(SimpleCPUOffloadNPUWorker, "_exec_probe_wrapped", False)
print("_exec_probe_wrapped:", wrapped)

# 看上游父类方法定义位置（真方法应在 vllm.v1.simple_kv_offload.worker）
from vllm.v1.simple_kv_offload.worker import (  # noqa: E402
    SimpleCPUOffloadWorker,
)
print("parent bind:", SimpleCPUOffloadWorker.bind_connector_metadata)
print("  parent qualname:", getattr(
    SimpleCPUOffloadWorker.bind_connector_metadata, "__qualname__", "?"))
print("same object as child's?",
      SimpleCPUOffloadWorker.bind_connector_metadata
      is SimpleCPUOffloadNPUWorker.bind_connector_metadata)

# 关键：NPU worker 是否 override 了 bind / get_finished（若否，则继承父类）
print("child has own bind in __dict__:",
      "bind_connector_metadata" in SimpleCPUOffloadNPUWorker.__dict__)
print("child has own get_finished in __dict__:",
      "get_finished" in SimpleCPUOffloadNPUWorker.__dict__)
print("child MRO:", [c.__name__ for c in SimpleCPUOffloadNPUWorker.__mro__])

# ★connector 层探针是否装上（offload.bind 恒 0 的所在地）
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E402
    SimpleCPUOffloadConnector,
)
print("connector bind:", SimpleCPUOffloadConnector.bind_connector_metadata)
print("  conn bind qualname:", getattr(
    SimpleCPUOffloadConnector.bind_connector_metadata, "__qualname__", "?"))
print("connector get_finished:", SimpleCPUOffloadConnector.get_finished)
print("  conn gf qualname:", getattr(
    SimpleCPUOffloadConnector.get_finished, "__qualname__", "?"))
print("connector _exec_probe_wrapped:",
      getattr(SimpleCPUOffloadConnector, "_exec_probe_wrapped", False))
sys.stdout.flush()
