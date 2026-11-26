"""阶段 6 测试脚手架：加载 vllm / vllm-ascend **真源码**（本机无 pip 装的 vllm）。

**为什么需要它**（对齐 `feedback/mock_910b_mock_tests_must_span_real_contract`）：

阶段 6 的 SC1/SC3/SC4/SC8 四个场景，其核心逻辑（`BlockPool` / `copy_blocks` /
`BudgetRefiner`）都是 **vllm 自身的 Python 业务逻辑**。按已固化决议
「mock 不模拟业务逻辑」，mock 里**不应**写它们的替身——否则测试就是在
「拿 mock 验 mock 自身」（同义反复），对被测真代码的缺陷零可见度。

**主人 2026-09-19 裁定**：改为**让测试直接加载并跑 vllm 真代码**，
mock 只提供这些真代码底下依赖的底层设施（张量分配 / Event / 传输 / 账本）。

**本机现状**：未 `pip install vllm`，但仓库内有归档真源码
`vllm_src/`（vLLM 官方）与 `vllm_ascend_src/`（vllm-ascend）。
直接 `import vllm.*` 会触发 vllm 全包 `__init__` 的重副作用链
（`vllm.distributed` → torch 自定义算子注册 → 在 torch 2.5 上
`infer_schema: Parameter output_shape has unsupported type list[int]` 而炸）。

**本模块的两招**（均为**测试脚手架**，不改仓库里 vllm 源码一行）：

1. `install_minimal_vllm_bridge()`：在 `mock_bootstrap.install()` **之前**，
   把 `vllm` / `vllm.utils` / `vllm.utils.torch_utils` / `vllm.logger`
   四个最浅的模块名 stub 出来，其中 `infer_schema` 用 **torch 自带真实现**
   （`torch.library.infer_schema`）。
   ★关键：C1（`mock_torch_npu/ops.py:174`）只 `from vllm.utils.torch_utils import
   infer_schema` 这一个名字——桥出它，mock 的 **44 个 `_C_ascend` op 就能真注册**
   （亲验：桥前 0 个，桥后 44 个）。否则 `mock_bootstrap` 会打印
   「C1 跳过（vllm 未装？）」并**一个 op 都不注册**，继而
   `swap_blocks_batch` 等 op 在真调用点 `AttributeError`。

2. `load_real_file()`：用 `importlib.util.spec_from_file_location`
   **按文件路径直接加载**目标真源码，**绕开包的 `__init__.py`**
   （vllm-ascend 的包 `__init__` 会连带 import 极重的依赖链）。
   ★配套 `stub_package()` 造空壳包层级，因为真文件内部用的是
   **绝对 import**（如 `from vllm_ascend.simple_kv_offload.npu_mem_ops import ...`），
   需要该模块名在 `sys.modules` 里可解析。

**容器内（vllm 已装）时的行为**：`_has_real_vllm()` 为真 ⟹ 直接 `import`，
不用 stub，也不 spec-load——保证「真包优先」，与本机脚手架互不干扰。

用法：
```python
from _real_src_loader import install_minimal_vllm_bridge, load_real_file, stub_package

install_minimal_vllm_bridge()          # ★必须在 mock_bootstrap.install() 之前
import mock_bootstrap; mock_bootstrap.install(strict=False)

stub_package("vllm_ascend", "vllm_ascend.simple_kv_offload")
mod = load_real_file(
    "vllm_ascend.simple_kv_offload.copy_backend",
    "vllm_ascend_src/vllm_ascend/simple_kv_offload/copy_backend.py",
)
```
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

__all__ = [
    "REPO",
    "VLLM_SRC",
    "VLLM_ASCEND_SRC",
    "install_minimal_vllm_bridge",
    "stub_package",
    "stub_module",
    "force_real_module",
    "unshadow_package",
    "load_real_file",
    "load_real_source",
    "has_real_package",
    "real_src_available",
    "require_real_src",
    "real_src_reason",
]

def _resolve_repo() -> Path:
    """真源码归档根所在仓（**mock 运行时仓**，不是加严仓）。

    优先级：``MOCK_REAL_SRC_ROOT``（显式给）→ ``_paths.REPO_ROOT``（mock 仓根，
    由 ``tests/_paths.py`` 解析）。★加严仓自己不存上游源码 —— 那是 mock 仓的
    前置条件（见 README「前置条件」）。两仓并列布局下两者指向同一处。
    """
    env = os.environ.get("MOCK_REAL_SRC_ROOT")
    if env:
        return Path(env)
    try:
        from _paths import REPO_ROOT  # noqa: PLC0415
        return REPO_ROOT
    except Exception:  # noqa: BLE001 - 无 _paths 时退化为本仓上两级
        return Path(__file__).resolve().parents[2]


REPO = _resolve_repo()

# 真源码归档根（CLAUDE.md「代码基线 = 本地归档」）
VLLM_SRC = REPO / "vllm_src"
VLLM_ASCEND_SRC = REPO / "vllm_ascend_src"


def real_src_available() -> bool:
    """上游真源码归档是否就位（决定跨契约用例能否跑）。"""
    return VLLM_SRC.is_dir() or VLLM_ASCEND_SRC.is_dir()


def require_real_src() -> None:
    """模块级守卫：上游真源码缺位时把整个测试模块 skip 掉。

    与「让 ImportError 冒出来」相比，skip 更诚实：缺归档是**环境未就位**，
    不是被测代码有缺陷。设 ``MOCK_REAL_SRC_ROOT`` 或把归档与两仓并列即可跑。
    """
    if real_src_available():
        return
    import pytest  # noqa: PLC0415

    pytest.skip(real_src_reason(), allow_module_level=True)


def real_src_reason() -> str:
    return (
        "上游真源码归档未就位：需要 "
        f"{VLLM_SRC} 或 {VLLM_ASCEND_SRC}（mock 仓的前置条件）。"
        "设置 MOCK_REAL_SRC_ROOT=<含 vllm_src 的目录> 或把两仓与归档并列放置。"
    )

_BRIDGED = False


def _is_fake_module(mod) -> bool:
    """判断 `mod` 是否是"假模块"（stub / 手工 ModuleType）。

    ★两个可靠判据（**都不能只靠 `_mock_stage6_stub` 标记**）：
    1. 我们自己的 stub：带 `_mock_stage6_stub = True`。
    2. **别人造的裸 `types.ModuleType`**：没有 `__file__`
       （★这是关键——`test_stage2_ops_hccl.py:373` 用
       `types.ModuleType("vllm")` + `sys.modules.setdefault` 塞假包，
       **没有也不会有我们的标记** ⟹ 只查标记必漏）。
    真模块必有 `__file__`；真包还必有 `__path__`。
    """
    if getattr(mod, "_mock_stage6_stub", False):
        return True
    # 命名空间包无 __file__ 但有 __path__（合法）⟹ 有 __path__ 即视为真
    if hasattr(mod, "__path__"):
        return False
    return not hasattr(mod, "__file__") or getattr(mod, "__file__", None) is None


def has_real_package(name: str) -> bool:
    """该包是否**已在环境里真装**（容器内 vllm 已装时为真）。"""
    if name in sys.modules:
        return not _is_fake_module(sys.modules[name])
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return not _is_fake_module(sys.modules.get(name))


def stub_module(name: str, *, package: bool = False, **attrs) -> types.ModuleType:
    """把一个模块名 stub 成空壳（`package=True` 时带 `__path__`）。

    ★只用于**桥接最浅的依赖**（让深层真文件能被加载），
    绝不用于伪造被测对象本身。
    """
    mod = types.ModuleType(name)
    if package:
        mod.__path__ = []  # type: ignore[attr-defined]
    for k, v in attrs.items():
        setattr(mod, k, v)
    mod._mock_stage6_stub = True  # type: ignore[attr-defined]
    sys.modules[name] = mod
    return mod


def stub_package(*names: str) -> None:
    """造空壳包层级（`__path__=[]`），使绝对 import 可解析。"""
    for n in names:
        if n not in sys.modules:
            stub_module(n, package=True)


def install_minimal_vllm_bridge() -> bool:
    """★必须在 `mock_bootstrap.install()` **之前**调用。

    做两件事：

    1. **把 `vllm_src/` 加进 `sys.path`** —— 这是归档真源码的根，
       使 `import vllm.v1.core.block_pool` 这类**正常 import** 能命中真文件。
       ★关键：**不能**用空壳 stub 顶替 `vllm` 包本身，否则
       `vllm.v1.core.kv_cache_utils` 这类真子模块会被 `__path__=[]` 堵死
       （亲验：报 `No module named 'vllm.v1.core.kv_cache_utils'`）。
    2. **只 stub 真会炸的重模块**（`vllm.distributed` 的自定义算子注册、
       `vllm.config` 的 pydantic 依赖）——它们与被测逻辑无关，
       且在 torch 2.5 上注册 `list[int]` schema 会直接 `ValueError`。

    `infer_schema` 用 **torch 自带真实现**（`torch.library.infer_schema`）
    ⟹ mock 的 C1（44 个 `_C_ascend` op）才能真注册。

    Returns:
        True = 本函数造了桥；False = 环境里已有真 vllm（无需桥）。
    """
    global _BRIDGED
    # ★★ 必须在**任何** `import vllm.*` 之前装上 mock 的 `torch_npu` 替身。
    #   容器内 vllm/vllm-ascend 真包在场时，`import vllm` 会**立即**加载 ascend
    #   平台插件 → `vllm_ascend.utils:34 import torch_npu` → 真 `torch_npu`
    #   → `torch_npu._C` dlopen **`libascend_hal.so`**（CANN runtime，我们未作假
    #   .so）⟹ `ImportError: libascend_hal.so: cannot open shared object file`，
    #   且 Python 会把 `vllm_ascend.utils` 的**半成品**留在 sys.modules，
    #   后续 `from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD` 报
    #   `(unknown location)`。
    #   本机无 vllm 真包、无 torch_npu 真包 ⟹ 该链永不发生 ⟹ 缺陷不外显
    #   （2026-09-20 阶段 7 容器内逐层追出，实测先装替身即全通）。
    try:
        from mock_torch_npu import module_stub as _mid_stub

        _mid_stub.install()
    except Exception:
        pass

    if has_real_package("vllm"):
        return False
    if _BRIDGED:
        return False

    if str(VLLM_SRC) not in sys.path:
        sys.path.insert(0, str(VLLM_SRC))

    from torch.library import infer_schema  # torch 自带真实现

    # 真包在场时不要覆盖（仅当真包 import 不了才 stub）
    if not _importable("vllm.distributed"):
        stub_module("vllm.distributed", package=True)
    if not _importable("vllm.config"):
        stub_module(
            "vllm.config",
            VllmConfig=object, ModelConfig=object, CacheConfig=object,
            ParallelConfig=object, SchedulerConfig=object,
            SpeculativeConfig=object, PoolerConfig=object, LoRAConfig=object,
        )
    # ★`vllm.utils.torch_utils`：真文件依赖很轻（stdlib+numpy+torch+envs+logger）
    #   ⟹ **优先加载真文件**（它有 `infer_schema` + `get_dtype_size` 等一堆符号，
    #   手写 stub 必然漏 ⟹ 曾致 SC1「单独跑过、全量跑挂」的顺序依赖缺陷：
    #   `test_stage2_ops_hccl.py:372` 打了个只含 `infer_schema` 的残缺桩，
    #   而 `kv_cache_utils.py:21` 还要 `get_dtype_size` ⟹ ImportError）。
    #   真文件加载失败才退回最小 stub。
    try:
        importlib.import_module("vllm.utils.torch_utils")
    except Exception:
        stub_module("vllm.utils.torch_utils", infer_schema=infer_schema)
    _BRIDGED = True
    return True


def _heal_broken_module(modname: str, *, required: tuple[str, ...] = ()) -> bool:
    """**安全自愈**：`modname` 若是残缺模块，尝试重载；**重载不成功则原样保留**。

    ★与 `force_real_module` 的区别：后者**先删再载**，若真文件不可得
    （如本机 `vllm_ascend_src` 不在 `sys.path`，`vllm_ascend` 只是别的测试
    留下的空壳）会把状态**弄得更糟**（从"空壳"变"完全 import 不了"）。
    本函数先验证能载，再换。

    Args:
        modname: 目标模块全名。
        required: 真模块必有的符号（缺则视为残缺，尝试重载）。

    Returns:
        True 表示确实执行了替换且新模块可用；False 表示未动（自愈不适用）。
    """
    mod = sys.modules.get(modname)
    if mod is not None and all(hasattr(mod, s) for s in required):
        return False  # 已健康
    saved = sys.modules.pop(modname, None)
    try:
        fresh = importlib.import_module(modname)
    except Exception:
        if saved is not None:
            sys.modules[modname] = saved  # ★回滚：宁可用旧的也别留"完全不可导入"
        return False
    if not all(hasattr(fresh, s) for s in required):
        sys.modules.pop(modname, None)
        if saved is not None:
            sys.modules[modname] = saved
        return False
    return True


def _heal_package_chain(dotted: str) -> bool:
    """确保 `dotted` **每一级都是真包**；把非真包（空壳 / 残缺）逐级替换。

    ★为什么需要：别的测试若把某个真包设成 `__path__ = []` 的空壳，
    真子模块就再也查找不到（`ModuleNotFoundError`）。而**本机**由于
    `vllm` 真包不存在，真子模块永远不会被 import ⟹ 该缺陷只在
    **真包在场**的容器里暴露（2026-09-20 阶段 7 实测）。

    替换是**安全的**：只在能成功导入真包时才换，失败则保留原状
    （同 `_heal_broken_module` 的取舍）。

    Args:
        dotted: 目标包全名（如 `vllm.model_executor.layers`）。

    Returns:
        True 若发生过替换。
    """
    changed = False
    parts = dotted.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        mod = sys.modules.get(name)
        healthy = mod is not None and not _is_fake_module(mod)
        if healthy and hasattr(mod, "__path__"):
            continue
        saved = sys.modules.pop(name, None)
        try:
            fresh = importlib.import_module(name)
        except Exception:
            if saved is not None:
                sys.modules[name] = saved
            continue
        if not hasattr(fresh, "__path__") and i < len(parts):
            sys.modules.pop(name, None)
            if saved is not None:
                sys.modules[name] = saved
            continue
        if saved is not None and saved is not fresh:
            changed = True
        # 清父包上的旧属性绑定，避免 `import_module` 走缓存
        if "." in name:
            parent_name, _, leaf = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, leaf, None) is saved:
                setattr(parent, leaf, fresh)
    return changed


def _importable(name: str) -> bool:
    """该模块名在 `sys.modules` 里可用（真模块或已 stub）即为真。"""
    if name in sys.modules:
        return not getattr(sys.modules[name], "_mock_stage6_stub", False)
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


def force_real_module(modname: str, *, required: tuple[str, ...] = ()):
    """把 `modname` **强制换回真模块**（清掉可能存在的残缺 stub）。

    ★为什么需要：别的测试文件（如 `test_stage2_ops_hccl.py:372`）会用
    `types.ModuleType` + `sys.modules.setdefault` 塞入**假包**
    （`vllm` / `vllm.utils` 都缺 `__path__` ⟹ 不是包）。
    此时 `import_module("vllm.utils.torch_utils")` **找不到真文件**，
    真源码在 import 期 `ImportError`，且**只在特定测试顺序下复现**。

    ⟹ 本函数沿**父链自顶向下**把 stub 全部清掉（含父包属性绑定），
    再让 Python 用真 `sys.path` 重新 import（`vllm_src` 已在 path）。

    Args:
        modname: 目标模块全名（如 `vllm.utils.torch_utils`）。
        required: 真模块必有的符号名（用于兜底断言，缺则 raise）。

    Returns:
        真模块对象。
    """
    parts = modname.split(".")
    # 自顶向下：把链上所有**假模块**清掉（父包若不是真包，子模块必定加载不到）
    #
    # ★第二类要清的：**半成品真模块** —— 真文件加载到一半抛异常时，Python 会把
    #   这个残缺模块**留在 `sys.modules`**（`__file__` 有值、但模块体后半段符号
    #   从未执行）。它**不是** `_is_fake_module` 认的假模块 ⟹ 只按假模块判据
    #   清不掉。特征 = 真文件在场但 `required` 符号缺失。
    #   实测（2026-09-20 阶段 7 容器）：`vllm_ascend.utils` 因 `:34 import torch_npu`
    #   触发真 `torch_npu` 加载失败（缺 `libascend_hal.so`）而残缺，
    #   后续 `from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD` 报
    #   `ImportError ... (unknown location)`；本机无 `torch_npu` 真包故不外显。
    for i in range(len(parts), 0, -1):
        name = ".".join(parts[:i])
        mod = sys.modules.get(name)
        if mod is None:
            continue
        if _is_fake_module(mod):
            sys.modules.pop(name, None)
        elif name == modname and required and not all(hasattr(mod, s) for s in required):
            # ★半成品真模块：只在其**可重载**时才清（否则宁留旧的，见
            #   `_heal_broken_module` 的同类理由）。
            _heal_broken_module(modname, required=required)
            if name not in sys.modules or not all(
                    hasattr(sys.modules[name], s) for s in required):
                continue
        # 清父包上的属性绑定（否则 import_module 直接返回旧对象）
        if "." in name:
            parent_name, _, leaf = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, leaf, None) is mod:
                try:
                    delattr(parent, leaf)
                except AttributeError:  # pragma: no cover
                    pass

    if modname not in sys.modules:
        importlib.import_module(modname)
    mod = sys.modules[modname]
    assert not getattr(mod, "_mock_stage6_stub", False), f"{modname} 仍是 stub"
    for sym in required:
        if not hasattr(mod, sym):
            raise AssertionError(f"{modname} 缺 {sym}（非真模块）")
    return mod


def unshadow_package(name: str):
    """去掉把真包遮成**非包**的 stub（`vllm.multimodal` 被 stub 后
    `vllm.multimodal.inputs` 会 `ModuleNotFoundError: not a package`）。

    真包在场时优先真包；真包不在时才保留 stub。
    """
    mod = sys.modules.get(name)
    if mod is None or not getattr(mod, "_mock_stage6_stub", False):
        return mod
    sys.modules.pop(name, None)
    if "." in name:
        parent_name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and getattr(parent, leaf, None) is mod:
            try:
                delattr(parent, leaf)
            except AttributeError:  # pragma: no cover
                pass
    try:
        return importlib.import_module(name)
    except Exception:
        sys.modules[name] = mod  # 真包加载不了 ⟹ 恢复 stub
        if "." in name:
            parent = sys.modules.get(name.rpartition(".")[0])
            if parent is not None:
                setattr(parent, name.rpartition(".")[2], mod)
        return mod


def load_real_file(modname: str, relpath: str | Path):
    """按**文件路径**加载真源码，绕开包的 `__init__.py`。

    Args:
        modname: 加载后注册到 `sys.modules` 的模块名（须与文件内部
            绝对 import 的预期一致，如 `vllm_ascend.core.xxx`）。
        relpath: 相对仓库根（或绝对）的真源码路径。

    Returns:
        加载好的模块对象。
    """
    path = Path(relpath)
    if not path.is_absolute():
        path = REPO / path
    if not path.is_file():
        raise FileNotFoundError(f"真源码文件不存在: {path}")

    # ★加载真源码前，先修 `vllm` 真包链上的空壳（容器内 vllm 真包在场时才会走到）。
    #   真源码模块体常 `from vllm.model_executor.layers.quantization... import ...`
    #   （如 `vllm/config/quantization.py:10`），若该包被别的测试弄成了
    #   `__path__ = []` 空壳，此处即 `ModuleNotFoundError`。
    #   本机 `vllm` 真包不存在 ⟹ 这些 import 永不发生 ⟹ 该缺陷不外显
    #   （2026-09-20 阶段 7 容器内实测）。
    if has_real_package("vllm"):
        _heal_package_chain("vllm.model_executor.layers")

    spec = importlib.util.spec_from_file_location(modname, str(path))
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        raise ImportError(f"无法为 {path} 建 spec")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod  # ★先注册再 exec（支持自引用/循环）
    spec.loader.exec_module(mod)
    return mod


def load_real_source(modname: str, relpath: str | Path, *, stubs: list[str] | None = None):
    """`stub_package(*stubs)` + `load_real_file(...)` 的组合便捷入口。"""
    if stubs:
        stub_package(*stubs)
    return load_real_file(modname, relpath)