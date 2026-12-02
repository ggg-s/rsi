"""F10：mock triton ascend 后端的**设备属性探测**（无真 NPU driver 时必挂）。

## 现象与真根因链（容器内亲验，2026-09-20）

TP=2 起来后、worker `init_device()` 阶段：

    vllm_ascend/worker/worker.py:501  init_device_properties_triton()
      → ops/triton/triton_utils.py:49  triton.runtime.driver.active.utils
                                        .get_device_properties(torch.npu.current_device())
        → triton/backends/ascend/driver.py:144  num_aic = self.get_aicore_num()
          → driver.py:156  self._load_mod()
            → driver.py:130  importlib...module_from_spec(npu_utils.so)
              → ImportError: libtorch_npu.so: cannot open shared object file

即 triton 的 ascend 后端要**现编/加载一个 `npu_utils` C 扩展**去读硬件属性；
该 `.so` 链接 `libtorch_npu.so`（我们没做、也不该做这个假 .so）。

★与 F7（`get_current_target`）的区别：F7 有 `TRITON_ASCEND_ARCH` env 正规覆盖通道，
本路径（`get_device_properties` / `get_aicore_num`）**没有任何 env 开关**
⟹ 只能在 mock 层直接替掉 `driver.active.utils`。

## 契约（vllm-ascend 消费点）

`vllm_ascend/ops/triton/triton_utils.py:49-54`：

    device_properties = triton.runtime.driver.active.utils.get_device_properties(dev)
    _NUM_AICORE     = device_properties.get("num_aicore", -1)
    _NUM_VECTORCORE = device_properties.get("num_vectorcore", -1)
    assert _NUM_AICORE > 0 and _NUM_VECTORCORE > 0, "Failed to detect device properties."

⟹ 必须给 **> 0** 的真值。

## 取值（910B1 真实规格）

- `num_aicore` = **24**（Ascend 910B 单 die 24 个 AI Core）
- `num_vectorcore` = **48**（每 AICore 配 2 个 Vector Core）
- `max_shared_mem` = 1（真 triton ascend driver `:144` 就返回字面量 1，
  注释 "temporarily added to avoid triton-compiler complain"）—— **照抄真实现**
"""

from __future__ import annotations

_installed = False

# Ascend 910B1 真实规格（与 SOC_VERSION=ascend910b1 一致）
NUM_AICORE = 24
NUM_VECTORCORE = 48
MAX_SHARED_MEM = 1  # 照抄 triton ascend driver 的真返回值


def install() -> None:
    """把 ``triton.runtime.driver.active.utils.get_device_properties`` 换成 mock。

    幂等；triton 不在场（本机无 triton）时静默跳过。
    """
    global _installed
    if _installed:
        return

    try:
        from triton.runtime import driver as _driver
    except Exception:  # noqa: BLE001 - 本机无 triton ⟹ 正常
        return

    # ★F21（2026-09-20 本机非容器环境实测暴露）：**不得直接 `getattr` 取 `active`
    #   的子属性**。triton 3.1（本机 x86）的 `driver.active` 是 `LazyProxy`，
    #   其 `__getattr__` 会 `_initialize_obj()` → `_create_driver()` →
    #   ``RuntimeError: 0 active drivers ([]). There should only be one.``
    #   （本机 triton 3.1 的 `backends` 只有 `amd`/`nvidia` 且都 inactive；
    #   容器内 triton 3.2 有 `ascend` backend 且 active ⟹ 不触发）。
    #   ⟹ `getattr(active, "utils", None)` 的默认值**保护不了**这条路径
    #   （异常在 `__getattr__` 内抛出，不是 AttributeError）。
    #   故：本函数整体 try/except 包裹，探测失败即静默跳过（真机有 ascend
    #   backend ⟹ 正常走完；本机无 ⟹ 无需 mock triton）。
    try:
        active = getattr(_driver, "active", None)
        utils = getattr(active, "utils", None) if active is not None else None
    except Exception:  # noqa: BLE001 - 无活跃 driver（本机 amd/nvidia 皆 inactive）
        _installed = True
        return
    if utils is None:
        _installed = True
        return

    # ★只在**真实现确实不可用**时才替换（真 NPU 环境不碰）
    if not _real_usable(utils):
        from .npu_runtime import resolve_soc_profile

        utils.get_device_properties = _get_device_properties
        utils.get_aicore_num = lambda device=None: int(resolve_soc_profile()["num_aicore"])
        utils.get_aivector_core_num = lambda device=None: int(resolve_soc_profile()["num_vectorcore"])
        if hasattr(utils, "get_arch"):
            utils.get_arch = lambda device=None: str(resolve_soc_profile()["soc_name"])

    _installed = True


def _real_usable(utils) -> bool:
    """探测真 ``get_device_properties`` 是否可用（可用则不替换）。"""
    fn = getattr(utils, "get_device_properties", None)
    if fn is None:
        return False
    try:
        fn("npu")
    except Exception:  # noqa: BLE001 - 无真 driver ⟹ 需 mock
        return False
    return True


def _get_device_properties(device=None) -> dict:
    """设备属性（对齐 triton ascend ``driver.py:141-148`` 的返回形状）。

    Args:
        device: 设备标识（真契约传 ``torch.npu.current_device()``）；mock 忽略。

    Returns:
        含 ``max_shared_mem`` / ``num_aicore`` / ``num_vectorcore`` 的 dict。
    """
    return {
        "max_shared_mem": MAX_SHARED_MEM,
        "num_aicore": NUM_AICORE,
        "num_vectorcore": NUM_VECTORCORE,
    }