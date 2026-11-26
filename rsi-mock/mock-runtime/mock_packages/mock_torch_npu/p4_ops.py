"""C2：P4 三算子的语义记账 + 校验钩子挂点。

背景（doc 34 §1.5 / 1x_18 实证）：
``swap_blocks`` / ``swap_blocks_batch`` / ``device_print_tensor`` 三兄弟在 C++ 侧
**先取 ``c10_npu::getCurrentNPUStream()`` 再调 ``aclrt*``**（``torch_binding.cpp:149/304/728``）。
mock 环境不装真 torch_npu → C++ 侧不参与；但 Python 调用点（``torch.ops._C_ascend.*``）
仍会走到，故本模块给这三兄弟补上 **带语义的记账**，让阶段 5 的 CV1/CV2 校验器有据可读。

与 A3（假 ``libascendcl.so``）的分工：
- **A3 记的是**底层 memcpy 事实（「发生了 N 字节搬移」）；
- **C2 记的是**上层语义事实（「哪个算子在哪个 direction 下搬了哪些 block」）。

★三条 call site 硬事实（主代理亲验）：
- ``swap_blocks_batch`` 的 Python 调用点**无 ``enable_custom_op()`` 守卫**
  （``kv_offload/cpu_npu.py:217`` / ``simple_kv_offload/npu_mem_ops.py:99``）→ mock 下必被调用。
- ``device_print_tensor`` 经 ``vllm_ascend.utils.device_print``（``utils.py:251``）转发，
  且 ``_mark_op_side_effectful`` 是**假保险**（``torch.fx.node.has_side_effect`` 返回 fn 本身，
  不抛 AttributeError）→ mock 缺 op 时错误延后到真调用点才爆。
- ``transpose_kv_cache_by_block``（C3）**有** ``enable_custom_op()`` 守卫
  （``mooncake_hybrid_connector.py:855``）→ mock 下 ``enable_custom_op()`` 为 False，**不触发**。

记账格式（JSONL，一行一事件，供阶段 5 校验器解析）::

    {"op": "swap_blocks_batch", "direction": 0, "n": 4, "sizes": [4096, ...]}
    {"op": "device_print_tensor", "kind": "aclrtMemcpyAsync", "dir": "D2H", "nbytes": 512}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

# 与 A3 假 .so 的记账文件区分：A3 是「裸字节流」，C2 是「带语义 JSONL」
LEDGER_PATH = Path(os.environ.get("MOCK_P4_LEDGER", "/tmp/mock_p4_ledger.jsonl"))

# direction 码 → 语义名（真值取自 csrc/torch_binding.cpp:152-166 的 switch）
_DIRECTION_NAMES: dict[int, str] = {
    0: "H2D",   # ACL_MEMCPY_HOST_TO_DEVICE
    1: "D2H",   # ACL_MEMCPY_DEVICE_TO_HOST
    2: "D2D",   # ACL_MEMCPY_DEVICE_TO_DEVICE
}


def _now_us() -> int:
    return int(time.time() * 1_000_000)


def record(event: dict[str, Any]) -> None:
    """向 JSONL 账本追加一条事件（带时间戳）。"""
    event = {"ts_us": _now_us(), **event}
    try:
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass  # 记账失败不影响主流程（mock 目标是跑通业务路径）


# --- 校验钩子挂点（阶段 5 填实；当前为 no-op）---

def cv1_memcpy(src: Any, dst: Any, count: int, kind: Any) -> bool:
    """CV1/H2：搬移一致性（方向正确 + 长度非负 + src/dst 非空）。

    阶段 5 实装为真校验；当前 no-op 返回 True（门② 在阶段 5 才生效）。
    """
    return True


def cv1_batch(srcs: Any, dsts: Any, sizes: Any, direction: int) -> bool:
    """CV1/H2（批量）：源集合 == 目标集合基数一致 + 每对长度合法。"""
    return True


def cv2_identity(srcs: Any, dsts: Any) -> bool:
    """CV2/H3：逻辑身份 ↔ 物理位置映射的合法性与单射性。"""
    return True


# --- 三算子的带语义包装 ---

def _as_list(x: Any) -> list | None:
    """把 tensor/ndarray/list 统一成 Python list（失败返回 None）。"""
    if x is None:
        return None
    try:
        if hasattr(x, "tolist"):
            return x.tolist()
    except Exception:
        return None
    try:
        return list(x)
    except TypeError:
        return None


def on_swap_blocks(src: Any, dst: Any, count: int, kind: Any) -> None:
    """``swap_blocks`` 记账 + CV1 钩子。"""
    record({"op": "swap_blocks", "count": int(count), "kind": kind})
    cv1_memcpy(src, dst, int(count), kind)


def on_swap_blocks_batch(
    src_ptrs: Any, dst_ptrs: Any, sizes: Any, direction: int
) -> None:
    """``swap_blocks_batch`` 记账 + CV1/CV2 钩子。

    ★入参是 **CPU int64 张量**（指针数组 / 长度数组），非 NPU 张量
    （``torch_binding.cpp:132-137`` 有 TORCH_CHECK 强校验）。
    """
    n = 0
    try:
        n = int(src_ptrs.size(0))
    except Exception:
        lst = _as_list(src_ptrs)
        n = len(lst) if lst is not None else 0

    sizes_list = _as_list(sizes)
    record({
        "op": "swap_blocks_batch",
        "direction": int(direction),
        "dir_name": _DIRECTION_NAMES.get(int(direction), f"UNKNOWN({direction})"),
        "n": n,
        "sizes": sizes_list[:64] if isinstance(sizes_list, list) else None,
        "total_bytes": sum(sizes_list) if isinstance(sizes_list, list) else None,
    })
    cv1_batch(src_ptrs, dst_ptrs, sizes, int(direction))
    cv2_identity(src_ptrs, dst_ptrs)


def on_device_print_tensor(tensor: Any) -> None:
    """``device_print_tensor`` 记账：D2H 方向 + 字节数。

    ★语义（主代理亲验 ``torch_binding.cpp:710-744``）：

    - ``:719``  **CPU 张量** → ``host_tensor_snapshot = tensor.contiguous().clone()``
      → **无 D2H**（直接 enqueue 打印任务）
    - ``:736``  **NPU(PrivateUse1) 张量** → ``aclrtMemcpyAsync(..., ACL_MEMCPY_DEVICE_TO_HOST, stream)``
      → **有 D2H**
    - ``:713-717`` 有 ``TORCH_CHECK``：只允许 CPU / PrivateUse1 两种 device
    """
    nbytes = 0
    is_cpu = None
    try:
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        # ★正确 API：`device` 是**属性**（不是方法），`torch.device` 用 `.type` 判类
        #   （原实装写 `tensor.device().is_cpu()` 双重误用 → TypeError 被裸 except 吞
        #    → is_cpu 恒为 None → 恒走 D2H 分支；2026-09-18 修正）
        dev = tensor.device
        is_cpu = dev.type == "cpu"
    except Exception:
        pass

    hit_d2h = is_cpu is False
    record({
        "op": "device_print_tensor",
        "nbytes": nbytes,
        "dir": "D2H" if hit_d2h else None,
        "is_cpu": is_cpu,
    })
    if hit_d2h:
        cv1_memcpy(tensor, None, nbytes, "D2H")


def ledger_path() -> str:
    return str(LEDGER_PATH)


def read_ledger() -> list[dict]:
    """读回全部事件（供自测/校验器）。"""
    if not LEDGER_PATH.is_file():
        return []
    out: list[dict] = []
    with LEDGER_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


__all__ = [
    "record", "read_ledger", "ledger_path", "LEDGER_PATH",
    "on_swap_blocks", "on_swap_blocks_batch", "on_device_print_tensor",
    "cv1_memcpy", "cv1_batch", "cv2_identity",
]