"""``vllm_ascend.vllm_ascend_C`` 扩展 stub（v0.30 适配 B11）。

## 为什么需要（2026-10-10，容器内实测 + ld.so 追踪）

v0.30 的 vllm-ascend 会**惰性**导入包内 C 扩展 ``vllm_ascend.vllm_ascend_C``
（真机是 setup.py 编出的
``vllm_ascend_C.cpython-312-aarch64-linux-gnu.so``）：

- ``vllm_ascend/utils.py:571 enable_custom_op()``：`import vllm_ascend.vllm_ascend_C`
- ``vllm_ascend/platform.py:132``：`import_module("vllm_ascend.vllm_ascend_C")`

★**断裂链**（LD_DEBUG=files 追踪 EngineCore 进程）：
1. **我们的 ``vllm_ascend_src/vllm_ascend/`` 是干净检出，没有这个 ``.so``**
   （v0.23 那版树里带着镜像自带的 ``.so``，故 v0.23 不露此问题）。
2. Python 逐级找不到 → **经 editable 安装的 MetaPathFinder 回落**到镜像
   ``/vllm-workspace/vllm-ascend/vllm_ascend/vllm_ascend_C...so``（**v0.23、
   8 月 17 日**的产物，`readelf -d` 实测 `NEEDED libruntime.so / libascendcl.so /
   libopapi.so / libtorch_npu.so`）。
3. 该 .so dlopen 时拉入**真 CANN 的 `libruntime.so`**（`/usr/local/Ascend/...`，
   mock 未做假 runtime）→ 随后因缺 `libascend_hal.so` **import 失败** →
   Python **回滚（dlclose）** 已映射的整组库（ld.so 打
   ``destroying link map``）→ **glibc 的 TLS slotinfo 被作废**。
4. 之后 `ProcessGroupGloo` 构造要起线程 ⟹ glibc
   ``dl-tls.c:618 _dl_allocate_tls_init: Assertion `listp != NULL' failed``
   ⟹ EngineCore 硬崩（`Inconsistency detected by ld.so`），
   `RuntimeError: Engine core initialization failed`。

## 为什么用「sys.modules 预注册 stub」而非放一个 .so

- **放 .so**：要么放镜像的（同上崩），要么把我们 ``vllm_ascend_C_meta`` 的桥
  ``libvllm_ascend_C.so`` 改名塞进来 —— 但桥在 2.3b 已 `torch.ops.load_library`
  加载过，再被包 import 一次会**二次注册 `TORCH_LIBRARY(_C_ascend)`** ⟹
  torch 规定同 namespace 唯一 ⟹ **terminate**。
- **预注册 stub**：`_C_ascend` 的全部 op 已由 2.3b 的桥（真 host 逻辑 + CPU 双
  key）**注册完毕**，包 import 该扩展的目的只是「触发注册」；stub 让其 import
  成为**无害空操作**，正是 mock 期望（对齐 `mock_torch_npu` 的替身手法）。

## 语义与边界

stub 不提供任何真函数 —— `platform.py:132` 之后调的是
`torch.ops._C_ascend.get_physical_device_id(...)`（**走 torch op 命名空间**，
由 2.3b 的桥提供），**不经过**本模块。⟹ 本 stub 仅需「存在且可 import」。
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

# ★只遮蔽 C 扩展本体 `vllm_ascend.vllm_ascend_C`（它是拉入真 CANN、触发
#   dlclose-TLS 崩溃的元凶）。★**不**遮蔽 `vllm_ascend.meta_registration`：
#   亲验该文件（v0.30 `meta_registration.py`）是**纯 Python**——
#   `Library("_C_ascend","IMPL")` + `register_meta_if_necessary`（带
#   `hasattr(torch.ops._C_ascend, <op>)` 守卫，op 未注册即 skip）⟹ 正常 import
#   无害且能补齐 meta 实现；遮蔽它反而丢功能（SR：不替 vllm 做多余决策）。
_SHADOWED = (
    "vllm_ascend.vllm_ascend_C",
)


def _make_stub(fullname: str) -> ModuleType:
    """造一个可被 import 系统接受的无害子模块替身。"""
    mod = ModuleType(fullname)
    mod.__spec__ = ModuleSpec(fullname, loader=None)
    mod._mock_vllm_ascend_ext = True  # type: ignore[attr-defined]  # 幂等/自识别标记
    return mod


def install() -> None:
    """把 ``vllm_ascend.vllm_ascend_C`` / ``meta_registration`` 预注册为 stub。

    ★必须在任何 ``import vllm_ascend``（尤其 worker 惰性触发 `enable_custom_op`
    / `get_physical_device_id`）**之前**调用。mock 侧在 `bootstrap.install()`
    的 2.3d 步（桥加载之后）装入。
    """
    for fullname in _SHADOWED:
        existing = sys.modules.get(fullname)
        if existing is not None and getattr(
            existing, "_mock_vllm_ascend_ext", False
        ):
            continue  # 已装（幂等）
        sys.modules[fullname] = _make_stub(fullname)
