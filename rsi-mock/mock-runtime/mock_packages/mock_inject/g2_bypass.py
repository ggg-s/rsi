"""G2：图编译 / profiling / xlite / 调试监控四条旁路（B6 / B7 / B12 / B14）。

依据 doc 37 §7 G2 + 主代理**亲验真源码**（2026-09-19，基线 `vllm_ascend_src/`）。

**★核心事实（决定了本模块的形态）——四条旁路的真实触发条件**

主代理逐一核真源码后发现：**四条旁路在 DSV4 基线下默认都不触发**，且真源码
**大多已自带"缺库即跳过"的护栏**。故本模块采用 **"装好但惰性"（install-but-inert）**：
把 stub 备好，**不主动改任何真模块语义**；一旦 mock 配置真的开启这些路径（如
`dump_config_path` / `xlite_graph_config.enabled` / profiling），stub 立即顶用不崩。

| 旁路 | 真锚点（主代理亲验） | DSV4 默认是否触发 | 真源码自带护栏？ |
|---|---|---|---|
| **B6** npugraph_ex / torchair | `compilation/compiler_interface.py:149 npugraph_ex_compile()`；`patch/worker/patch_npugraph_ex_triton.py:25-37`（`try: import npugraph_ex` / `except ImportError: import torchair`） | ❌ 不触发（无 `--compilation-config` 即不走 compile 后端） | ✅ **有**：`patch/worker/__init__.py:59-61` 已 `try/except ImportError: pass` |
| **B7** profiling / dump | `profiler/torch_npu_profiler.py`（用 `torch_npu.profiler.*`）；★**无 `topiops` 模块**（原伪码写错） | ❌ 不触发（需 `VLLM_TORCH_PROFILER_DIR` 等显式开启） | ⚠️ 部分（依赖 torch_npu.profiler 存在） |
| **B12** xlite | `xlite/xlite.py:34` `from xlite._C import AttnMeta, AttnMHA, Runtime, ScoringFuncSigmoid, ScoringFuncSoftmax`；`xlite/utils.py:28` `from xlite._C import Model, ModelConfig`；门控 `platform.py:665 ascend_config.xlite_graph_config.enabled` | ❌ 不触发（`xlite_graph_config.enabled` 默认 **False**，`ascend_config.py:686`） | ❌ **无**（一旦 enabled 就裸 import `xlite._C`，无库即崩） |
| **B14** msprobe / ms_service_metric / dtype 属性 | `worker/model_runner_v1.py:346 from msprobe.pytorch import PrecisionDebugger`（**裸 import，无 try**）；`eplb/core/eplb_worker.py:371` ms_service_metric（**已 try/except Exception**）；`device/mxfp_compat.py:9-11 getattr(torch_npu, "float8_e8m0fnu", getattr(torch, ...))` | ❌ 不触发（`dump_config_path` 默认 **None**，`ascend_config.py:97`） | ⚠️ 部分：ms_service_metric 有；**msprobe 的 PrecisionDebugger 分支无**；dtype 全有 `getattr` 默认值 |

**★为什么仍是"必须装"**：
① **B12 真源码无护栏** —— 谁一旦在 `additional_config` 里开 `xlite_graph_config.enabled`，
   就裸 `import xlite._C`，mock 无此库 ⟹ 直接 `ModuleNotFoundError` 崩启动；
② **B14 的 msprobe 分支**在 `cudagraph_mode == NONE` 时**裸 import**（`:346`），
   只靠"默认不开 dump"侥幸不崩 ⟹ 属**配置一改就崩**的隐患；
③ K2 热插拔要求"换模型不崩"，而这些旁路是**跨模型通用**的启动风险面。

**★共同设计原则**（对齐 feedback `mock_910b_hardware_not_software_behavior`）：
只补**硬件触达动作的替代物**（图编译器 / profiler 后端 / 图库 C 扩展 / 调试探针），
**不动** vllm 业务逻辑；且**只在缺失时补**（已存在则不覆盖），保留"被调用过"的事实。
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

__all__ = [
    "install_graph_bypass",
    "install_profiling_bypass",
    "install_xlite_bypass",
    "install_debug_monitor_bypass",
    "get_bypass_calls",
    "get_import_failures",
    "install",
]


# ★调用记账（测试读）：证明"被调用过"的事实被保留，而非静默失效
_BYPASS_CALLS: dict[str, list[Any]] = {
    "b6_compile": [],
    "b7_profile": [],
    "b12_xlite_c": [],
    "b14_msprobe": [],
}

# ★非预期 import 失败（区别于"环境未装"的正常跳过）——沿用 G4 的 A5 教训
_IMPORT_FAILURES: list[tuple[str, str]] = []


def get_bypass_calls() -> dict[str, list[Any]]:
    """返回各旁路的调用记账（测试读）。"""
    return {k: list(v) for k, v in _BYPASS_CALLS.items()}


def get_import_failures() -> list[tuple[str, str]]:
    """返回旁路安装时的**非预期** import 失败（★A5 教训：不静默吞）。"""
    return list(_IMPORT_FAILURES)


def _ensure_parent_packages(mod_name: str) -> None:
    """确保 ``mod_name`` 的各级父包都在 sys.modules（否则 import 报父包缺失）。

    ★亲测（阶段 3 G4）：只塞子模块 → 报 ``ModuleNotFoundError: No module named 'x'``；
    父包（含中间层）必须齐备，且父包要设 ``__path__``。

    ★★真包优先（2026-09-20 阶段 7，与 `g4_bypass` 同款修正）：
    原 ``if parent not in sys.modules`` 判据太弱 —— 真包**尚未被 import** 时
    会塞 ``__path__ = []`` 空壳，永久堵死真子模块（容器内暴露、本机不外显）。
    """
    import importlib

    parts = mod_name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            try:
                importlib.import_module(parent)  # ★真包优先
            except Exception:
                p = ModuleType(parent)
                p.__file__ = None  # type: ignore[assignment]
                p.__path__ = []    # type: ignore[attr-defined]
                sys.modules[parent] = p
        child = ".".join(parts[:i + 1])
        if child in sys.modules:
            setattr(sys.modules[parent], parts[i], sys.modules[child])


# ============================================================
# B6: npugraph_ex / torchair 图编译旁路
# ============================================================

def _is_real_file_module(mod) -> bool:
    """模块探测必须容忍惰性模块代理。

    新版本 torch_npu 会把 ``npugraph_ex`` 注册成"未初始化懒模块"，访问
    ``__file__`` 会抛 AttributeError（"before npugraph_ex is initialized"）。
    这里把"取不到 __file__"视为"非落盘真模块"，交由遮蔽逻辑处理；
    真模块（有磁盘文件）仍不覆盖。
    """
    try:
        return getattr(mod, "__file__", None) is not None
    except Exception:
        return False


def install_graph_bypass() -> None:
    """B6：遮蔽 ``npugraph_ex`` / ``torchair`` 图编译后端。

    ★真锚点（主代理亲验）：
    - 编译入口 `compilation/compiler_interface.py:149 npugraph_ex_compile()`
      —— 函数体内 `try: import npugraph_ex as nge ... except ImportError: import torchair`
      **自身有 try/except**，但**只兜 import，不兜后续 `nge.CompilerConfig()` 等调用**；
    - patch 入口 `patch/worker/__init__.py:59-61` 已 `try/except ImportError: pass`。

    ★做法：造**惰性替身包**（`__file__=None`），使 `import npugraph_ex` / `import torchair`
    **成功但无害**：
    - `CompilerConfig()` → 记账并返回 MagicMock（后续属性访问不崩）
    - `_process_kwargs_options(...)` → 记账返回空
    - 其余属性 → MagicMock 兜底 + 记账

    ⟹ 效果 = 图编译"跑了但没真编译"（保留调用事实，不产真图），
    与 G4 B13「保留被调用 + 跳过副作用」同一原则。
    """
    for mod_name in ("npugraph_ex", "torchair"):
        existing = sys.modules.get(mod_name)
        if existing is not None:
            # 真包已在（真机环境）→ **不覆盖**；懒模块代理按"未落盘"处理
            if _is_real_file_module(existing):
                continue
            # ★幂等守卫（2026-09-19 实测踩坑）：**替身自己**也 `__file__ is None`，
            # 若只用 `__file__` 判就会把替身当"缺失"反复重建 ⟹ 必须用显式标记区分。
            if getattr(existing, "_mock_g2_fake", False):
                continue
        _ensure_parent_packages(mod_name)
        sys.modules[mod_name] = _make_fake_graph_module(mod_name)
        # 子模块也要备（真源码 import 的是 `npugraph_ex.core._concrete_graph` 等）
    # 真源码触达的子模块（亲验 patch_npugraph_ex_triton.py:26-29 / compiler_interface.py:171）
    for sub in ("npugraph_ex.core._concrete_graph",
                "npugraph_ex.npu_fx_compiler",
                "npugraph_ex.configs.compiler_config",
                "npugraph_ex.configs.npugraphex_config",
                "torchair.core._concrete_graph",
                "torchair.npu_fx_compiler"):
        _sub = sys.modules.get(sub)
        if _sub is not None and (
            _is_real_file_module(_sub) or getattr(_sub, "_mock_g2_fake", False)
        ):
            continue  # 真包里已有 或 已是本模块替身（幂等）
        parent, _, leaf = sub.rpartition(".")
        _ensure_parent_packages(sub)
        m = _make_fake_graph_module(sub)
        sys.modules[sub] = m
        if parent in sys.modules:
            setattr(sys.modules[parent], leaf, m)


def _make_fake_graph_module(mod_name: str) -> ModuleType:
    """造惰性图编译替身模块（`CompilerConfig` 记账，属性 MagicMock 兜底 + 记账）。"""
    mod = ModuleType(mod_name)
    mod.__file__ = None  # type: ignore[assignment]
    mod.__path__ = []    # type: ignore[attr-defined]
    mod._mock_g2_fake = True  # type: ignore[attr-defined]  # ★幂等标记（区分"真包"与"替身"）

    class CompilerConfig:
        """真：npugraph_ex 的编译配置；mock：记账 + 任意属性可读写。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _BYPASS_CALLS["b6_compile"].append(("CompilerConfig", args, kwargs))
            self._opts: dict[str, Any] = {}

        def __getattr__(self, name: str):
            if name.startswith("_"):
                raise AttributeError(name)
            return self._opts.get(name, MagicMock(name=f"{mod_name}.CompilerConfig.{name}"))

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_opts":
                object.__setattr__(self, name, value)
            else:
                self._opts[name] = value

    def _process_kwargs_options(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """真：处理编译 kwargs；mock：记账返回空 dict（不产真配置）。"""
        _BYPASS_CALLS["b6_compile"].append(("_process_kwargs_options", args, kwargs))
        return {}

    mod.CompilerConfig = CompilerConfig          # type: ignore[attr-defined]
    mod._process_kwargs_options = _process_kwargs_options  # type: ignore[attr-defined]
    # 真源码还会取 `_is_symlist` / `_unpack_meta_list`（patch_npugraph_ex_triton.py:27-36）
    mod._is_symlist = lambda *a, **k: False      # type: ignore[attr-defined]
    mod._unpack_meta_list = lambda *a, **k: []   # type: ignore[attr-defined]

    def __getattr__(name: str):  # noqa: D105
        if name.startswith("__"):
            raise AttributeError(name)
        _BYPASS_CALLS["b6_compile"].append((f"attr:{name}", (), {}))
        m = MagicMock(name=f"{mod_name}.{name}")
        return m

    mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
    return mod


# ============================================================
# B7: profiling / dump 旁路
# ============================================================

def install_profiling_bypass() -> None:
    """B7：遮蔽 profiling 后端（`torch_npu.profiler`）。

    ★真锚点（主代理亲验）：
    - `profiler/torch_npu_profiler.py` 用 `torch_npu.profiler.profile(...)` /
      `_ExperimentalConfig` / `ExportType` / `ProfilerLevel` / `AiCMetrics` / `ProfilerActivity`。
    - ★**真源码中没有 `topiops` 模块**（`grep -rn topiops vllm_ascend_src/` → 0 命中）；
      原伪码 `import topiops` 是**错的**，已删除该分支。

    ★做法：**只在 torch_npu 在场时**给它补一个 no-op `profiler` 命名空间属性
    （torch_npu 由阶段 1 的 stub 提供）；torch_npu 不在场则跳过（真源码的
    profiler 路径也不会被走到）。**不建** `topiops`（真源码不 import）。
    """
    try:
        import torch_npu  # type: ignore
    except (ImportError, ModuleNotFoundError):
        return  # torch_npu 未装（裸环境）——profiler 路径不可达，正常跳过

    if getattr(torch_npu, "_mock_profiler_installed", False):
        return

    class _ProfileCtx:
        """真：`torch_npu.profiler.profile(...)` 上下文管理器；mock：记账 no-op。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _BYPASS_CALLS["b7_profile"].append(("profile", args, kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

        def start(self) -> None:
            _BYPASS_CALLS["b7_profile"].append(("start", (), {}))

        def stop(self) -> None:
            _BYPASS_CALLS["b7_profile"].append(("stop", (), {}))

        def step(self) -> None:
            _BYPASS_CALLS["b7_profile"].append(("step", (), {}))

    prof = ModuleType("torch_npu.profiler")
    prof.__file__ = None  # type: ignore[assignment]
    prof.profile = _ProfileCtx                       # type: ignore[attr-defined]
    prof._ExperimentalConfig = MagicMock(name="torch_npu.profiler._ExperimentalConfig")
    prof.ExportType = MagicMock(name="torch_npu.profiler.ExportType")
    prof.ProfilerLevel = MagicMock(name="torch_npu.profiler.ProfilerLevel")
    prof.AiCMetrics = MagicMock(name="torch_npu.profiler.AiCMetrics")
    prof.ProfilerActivity = MagicMock(name="torch_npu.profiler.ProfilerActivity")

    torch_npu.profiler = prof                      # type: ignore[attr-defined]
    torch_npu._mock_profiler_installed = True      # type: ignore[attr-defined]


# ============================================================
# B12: xlite 旁路（★真源码无护栏，最危险的一条）
# ============================================================

# 真源码 `xlite._C` 被 import 的具体符号（主代理亲验 xlite.py:34 + utils.py:28）
_XLITE_C_SYMBOLS = (
    "AttnMeta", "AttnMHA", "Runtime",
    "ScoringFuncSigmoid", "ScoringFuncSoftmax",
    "Model", "ModelConfig",
)


def install_xlite_bypass() -> None:
    """B12：遮蔽 `xlite._C`（真包是 openEuler GVirt 的 C 扩展）。

    ★为什么必须（亲验 `platform.py:665` + `ascend_config.py:686`）：
    `xlite_graph_config.enabled` 默认 **False**，一旦被 `additional_config` 打开：
    ```
    parallel_config.worker_cls = "vllm_ascend.xlite.xlite_worker.XliteWorker"
    ```
    → `xlite/xlite.py:34` **裸** `from xlite._C import AttnMeta, AttnMHA, Runtime, ...`
    → mock 无此库 ⟹ **ModuleNotFoundError 崩启动**。真源码此处**无 try/except**。

    ★做法：造 `xlite` 包 + `xlite._C` 子模块（`__file__=None`），
    提供**真源码 import 的全部 7 个符号**（用可实例化的 stub 类，非 MagicMock——
    因为真源码会 `AttnMeta(...)` 似的构造/传给上层）；其余属性 MagicMock 兜底 + 记账。
    """
    _cur = sys.modules.get("xlite._C")
    if _cur is not None:
        if _cur.__file__ is not None:
            return  # 真库已装 —— 不覆盖
        if getattr(_cur, "_mock_g2_fake", False):
            return  # ★已是本模块替身（幂等，同 B6 的踩坑修正）

    _ensure_parent_packages("xlite._C")
    xlite = sys.modules.get("xlite")
    if xlite is None:
        xlite = ModuleType("xlite")
        xlite.__file__ = None  # type: ignore[assignment]
        xlite.__path__ = []    # type: ignore[attr-defined]
        sys.modules["xlite"] = xlite

    c_mod = ModuleType("xlite._C")
    c_mod.__file__ = None  # type: ignore[assignment]
    c_mod._mock_g2_fake = True  # type: ignore[attr-defined]  # ★幂等标记

    for sym in _XLITE_C_SYMBOLS:
        # 每个符号造一个"可实例化 + 属性可访问"的 stub 类
        c_mod.__dict__[sym] = _make_xlite_symbol(f"xlite._C.{sym}")
    # 真源码 utils.py 里还有 `xlite._C.Model` 等被当类型用（isinstance/typing）

    def __getattr__(name: str):  # noqa: D105
        if name.startswith("__"):
            raise AttributeError(name)
        _BYPASS_CALLS["b12_xlite_c"].append(f"attr:{name}")
        m = MagicMock(name=f"xlite._C.{name}")
        c_mod.__dict__[name] = m
        return m

    c_mod.__getattr__ = __getattr__  # type: ignore[attr-defined]

    sys.modules["xlite._C"] = c_mod
    xlite._C = c_mod  # type: ignore[attr-defined]


def _make_xlite_symbol(qual: str) -> type:
    """造一个 xlite._C 符号的 stub 类（可构造、属性可读写、记账）。"""

    class _XliteSymbol:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _BYPASS_CALLS["b12_xlite_c"].append((qual, args, kwargs))
            self._attrs: dict[str, Any] = {}
            # 真源码常把位置参当配置字段用 ⟹ 记账而非丢弃
            self._args, self._kwargs = args, kwargs

        def __getattr__(self, name: str):
            if name.startswith("_"):
                raise AttributeError(name)
            return self._attrs.get(name, MagicMock(name=f"{qual}.{name}"))

        def __setattr__(self, name: str, value: Any) -> None:
            if name.startswith("_"):
                object.__setattr__(self, name, value)
            else:
                self._attrs[name] = value

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            _BYPASS_CALLS["b12_xlite_c"].append((f"{qual}()", args, kwargs))
            return self

        def __repr__(self) -> str:
            return f"<mock {qual}>"

    _XliteSymbol.__qualname__ = qual.rsplit(".", 1)[-1]
    _XliteSymbol.__name__ = qual.rsplit(".", 1)[-1]
    return _XliteSymbol


# ============================================================
# B14: 调试监控旁路（msprobe / ms_service_metric / dtype 属性）
# ============================================================

def install_debug_monitor_bypass() -> None:
    """B14：遮蔽 msprobe / ms_service_metric，并**断言** `torch_npu` dtype 属性齐备。

    ★真锚点（主代理亲验）：
    1. `worker/model_runner_v1.py:346`：`if dump_config_path is not None:` 分支内
       **裸** `from msprobe.pytorch import PrecisionDebugger`（**无 try/except**）
       ⟹ 一旦配置 dump 就崩；`:351` 的 `AclGraphDumper` 分支有 try 但**转成 RuntimeError raise**。
    2. `eplb/core/eplb_worker.py:371`：`from ms_service_metric.adapters.vllm.adapter import ...`
       —— **已由真源码 try/except Exception 包住**（缺库只 warning）。
    3. `device/mxfp_compat.py:9-11`：`getattr(torch_npu, "float8_e8m0fnu",
       getattr(torch, "float8_e8m0fnu", None))` —— ★**全部带默认值**，
       缺属性返 None **不崩** ⟹ mock **无需**补这些 dtype（原伪码"提供属性"是多余的）。
       但 `worker/model_runner_v1.py` 等处对 `torch_npu` 的 dtype 直接属性访问
       仍需存在 —— 由**阶段 1 的 B1（54 符号）保证**，此处加断言防回归。

    ★做法：
    - 造 `msprobe.pytorch.PrecisionDebugger` / `AclGraphDumper` 替身（记账 no-op）
    - 造 `ms_service_metric.*` 替身（记账；真源码本就容错，补上更稳）
    - **断言** `torch_npu.bfloat16` 存在（B1 回归门），缺失则记 `_IMPORT_FAILURES` 并告警
    """
    _install_msprobe_stub()
    _install_ms_service_metric_stub()
    _assert_torch_npu_dtypes()


def _install_msprobe_stub() -> None:
    """造 `msprobe.pytorch` 替身（`PrecisionDebugger` / `AclGraphDumper` 记账 no-op）。"""
    _cur = sys.modules.get("msprobe.pytorch")
    if _cur is not None:
        if _cur.__file__ is not None:
            return  # 真包已装 —— 不覆盖
        if getattr(_cur, "_mock_g2_fake", False):
            return  # ★已是本模块替身（幂等）

    class PrecisionDebugger:
        """真：msprobe 精度调试器（触 CANN dump）；mock：记账 no-op 上下文。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _BYPASS_CALLS["b14_msprobe"].append(("PrecisionDebugger", args, kwargs))
            self._started = False

        def start(self, *args: Any, **kwargs: Any) -> None:
            self._started = True
            _BYPASS_CALLS["b14_msprobe"].append(("start", args, kwargs))

        def stop(self) -> None:
            self._started = False
            _BYPASS_CALLS["b14_msprobe"].append(("stop", (), {}))

        def __enter__(self):
            self.start()
            return self

        def __exit__(self, *exc: Any) -> bool:
            self.stop()
            return False

        def __getattr__(self, name: str):
            if name.startswith("_"):
                raise AttributeError(name)
            return MagicMock(name=f"msprobe.pytorch.PrecisionDebugger.{name}")

    class AclGraphDumper(PrecisionDebugger):
        """真：ACL graph 版 dumper；mock：同 PrecisionDebugger。"""

    _ensure_parent_packages("msprobe.pytorch")
    pytorch = ModuleType("msprobe.pytorch")
    pytorch.__file__ = None  # type: ignore[assignment]
    pytorch.__path__ = []    # type: ignore[attr-defined]
    pytorch._mock_g2_fake = True  # type: ignore[attr-defined]  # ★幂等标记
    pytorch.PrecisionDebugger = PrecisionDebugger  # type: ignore[attr-defined]
    pytorch.AclGraphDumper = AclGraphDumper        # type: ignore[attr-defined]
    sys.modules["msprobe.pytorch"] = pytorch
    if "msprobe" in sys.modules:
        setattr(sys.modules["msprobe"], "pytorch", pytorch)

    # 顶层 `msprobe` 也备一个（有些路径 `import msprobe`）
    if "msprobe" not in sys.modules:
        top = ModuleType("msprobe")
        top.__file__ = None  # type: ignore[assignment]
        top.__path__ = []    # type: ignore[attr-defined]
        top.pytorch = pytorch  # type: ignore[attr-defined]
        sys.modules["msprobe"] = top


def _install_ms_service_metric_stub() -> None:
    """造 `ms_service_metric.adapters.vllm.adapter` 替身（记账 no-op）。

    ★真源码 `eplb_worker.py:371` 已 try/except，此 stub 是**加固**（保调用事实）。
    """
    sub = "ms_service_metric.adapters.vllm.adapter"
    _cur = sys.modules.get(sub)
    if _cur is not None:
        if _cur.__file__ is not None:
            return  # 真包已装 —— 不覆盖
        if getattr(_cur, "_mock_g2_fake", False):
            return  # ★已是本模块替身（幂等）

    def get_vllm_adapter(*args: Any, **kwargs: Any):
        _BYPASS_CALLS["b14_msprobe"].append(("get_vllm_adapter", args, kwargs))
        return MagicMock(name="ms_service_metric.adapter")

    def initialize_vllm_metric(*args: Any, **kwargs: Any) -> None:
        _BYPASS_CALLS["b14_msprobe"].append(("initialize_vllm_metric", args, kwargs))

    _ensure_parent_packages(sub)
    m = ModuleType(sub)
    m.__file__ = None  # type: ignore[assignment]
    m._mock_g2_fake = True  # type: ignore[attr-defined]  # ★幂等标记
    m.get_vllm_adapter = get_vllm_adapter              # type: ignore[attr-defined]
    m.initialize_vllm_metric = initialize_vllm_metric  # type: ignore[attr-defined]
    sys.modules[sub] = m
    parent = sub.rpartition(".")[0]
    if parent in sys.modules:
        setattr(sys.modules[parent], "adapter", m)


def _assert_torch_npu_dtypes() -> None:
    """★B14 回归门：`torch_npu` 的 dtype 属性**按真源码的真实契约**校验。

    ★★主代理亲验后的两处**纠错**（原伪码 + doc 37 §7 的表述均不准确）：

    1. **doc 37 引用的 `worker/model_runner_v1.py:346 getattr(torch_npu, "bfloat16")`
       在真源码中不存在** —— `grep -rn "bfloat16" vllm_ascend_src/vllm_ascend/worker/model_runner_v1.py`
       **0 命中**；且全仓 `grep -rn "torch_npu.bfloat16"` 也 **0 命中**。
    2. **真源码对 torch_npu dtype 的唯一用法是 `getattr(..., <默认值>)`**（`device/mxfp_compat.py:9-11`），
       且**带完整降级链**：`getattr(torch_npu, "float8_e8m0fnu", getattr(torch, "...", None))`
       + 后续 `if dtype is not None` 过滤（`:23-24`）⟹ **缺属性返 None 不崩**。

    ⟹ 故本函数**不**把"float16/float32 必须存在"当成硬要求（那会凭空造出真源码没有的需求）；
    只做**两件真源码支持的事**：
    - **bfloat16**：mock 的 B1 已提供（vllm/vllm-ascend 生态常用），缺失记 `_IMPORT_FAILURES` 告警；
    - **`getattr` 默认值安全性**：验证真源码依赖的那条降级链在 mock 下成立（即
      `getattr(torch_npu, "float8_e8m0fnu", getattr(torch, "float8_e8m0fnu", None))` 不抛异常）。
    """
    try:
        import torch_npu  # type: ignore
    except (ImportError, ModuleNotFoundError):
        return  # 裸环境：B1 未装，无法断言（正常跳过）
    except Exception as exc:  # noqa: BLE001
        _IMPORT_FAILURES.append(("torch_npu", repr(exc)))
        return

    # ① bfloat16（生态常用；mock B1 已提供）——缺失仅告警，不作硬失败
    if not hasattr(torch_npu, "bfloat16"):
        _IMPORT_FAILURES.append(
            ("torch_npu.bfloat16", "B1 未提供 bfloat16（生态常用，建议补齐；真源码未直接点访问）")
        )

    # ② 真源码依赖的 getattr 降级链必须安全（mock 下不得抛异常）
    try:
        import torch

        for name in ("float8_e8m0fnu", "float4_e2m1fn_x2"):
            getattr(torch_npu, name, getattr(torch, name, None))
        getattr(torch_npu, "hifloat8", None)
    except Exception as exc:  # noqa: BLE001
        _IMPORT_FAILURES.append(("torch_npu.getattr_chain", repr(exc)))


# ============================================================
# 统一入口
# ============================================================

def install() -> None:
    """装全部四条 G2 旁路（幂等；彼此不改同一符号）。"""
    install_graph_bypass()
    install_profiling_bypass()
    install_xlite_bypass()
    install_debug_monitor_bypass()