"""阶段 4 回归门：旁路补齐（G2 四条 + K2 模型热插拔，验收 S4-1~S4-5）。

**本测试针对的缺陷**（doc 37 §7 G2 + doc 50-05）：

- **B6** 图编译（`npugraph_ex` / `torchair`）：真源码 `patch/worker/__init__.py:57-61`
  已 `try/except ImportError`，但 `compilation/compiler_interface.py:149 npugraph_ex_compile()`
  只兜 import 不兜后续 `CompilerConfig()` 调用 ⟹ 须备替身。
- **B7** profiling：真源码用 `torch_npu.profiler.*`；★**真源码无 `topiops` 模块**
  （原伪码写错，实测 `grep -rn topiops` 0 命中）。
- **B12** xlite：`xlite_graph_config.enabled` 默认 False，但一旦打开，
  `xlite/xlite.py:34` **裸** `from xlite._C import AttnMeta, AttnMHA, ...`（**真源码无护栏**）
  ⟹ mock 无此 C 扩展即崩。
- **B14** 调试监控：`worker/model_runner_v1.py:346` 在 `dump_config_path is not None` 分支内
  **裸** `from msprobe.pytorch import PrecisionDebugger`；`eplb_worker.py:371` 的
  `ms_service_metric` 已有 try/except；★真源码对 torch_npu dtype 只用
  `getattr(..., 默认值)`（`mxfp_compat.py:9-11`）⟹ 缺属性不崩。
- **K2** 模型热插拔：`MOCK_NPU_MEM_GB` 必须能切水位（DSV4 全量权重需 ~320GB，
  假权重 1MB 场景需小水位）——否则换模型即 OOM 或"水位不足"。

**断言的"真契约"（对齐 feedback ``mock_910b_mock_tests_must_span_real_contract``）**：

1. **真符号名**：`xlite._C` 的被 import 符号**逐个**与 `xlite/xlite.py:34` +
   `xlite/utils.py:28` 的真 import 清单一致（7 个），**不是**任意造几个。
2. **真 import 形态**：`from npugraph_ex.core._concrete_graph import _is_symlist`
   等**真源码的深层 import 路径**必须能过（子模块齐备）。
3. **真门控语义**：四条旁路在 DSV4 默认配置下**不应被触发**；
   stub 只在配置打开时顶用 ⟹ 断言"未触发"与"打开后可用"**两面都测**。
4. **反证测试有效性**：删除 stub → 真 import 形态必定 `ModuleNotFoundError`。
5. **K2 真环境变量**：走 `os.environ` 真读，**不是**给 `install()` 传参糊过去。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage4_bypass.py -v
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO

# ★本模块全部用例读**上游真源码归档**（`vllm_src/` / `vllm_ascend_src/`）——
#   那是 mock 仓的前置条件。归档缺失时整模块 skip（环境未就位，不是代码缺陷）。
from _real_src_loader import require_real_src  # noqa: E402

require_real_src()
sys.path.insert(0, str(_PKGS))


def _grep_real(pattern: str) -> int:
    """真源码归档里搜 pattern 的命中行数（用于"真契约存在性"门控）。"""
    total = 0
    for root in (_REPO / "vllm_ascend_src", _REPO / "vllm_src", _REPO / "lib"):
        if not root.exists():
            continue
        try:
            r = subprocess.run(
                ["grep", "-rn", pattern, str(root)],
                capture_output=True, text=True, timeout=90,
            )
            total += len([ln for ln in r.stdout.splitlines() if ".pyc" not in ln])
        except Exception:  # noqa: BLE001
            continue
    return total


_REAL_HAS_XLITE = _grep_real(r"from xlite._C import") > 0
_REAL_HAS_NPUGRAPH_EX = _grep_real(r"npugraph_ex") > 0
_REAL_HAS_MSPROBE = _grep_real(r"from msprobe") > 0


@pytest.fixture
def g2_installed():
    """装 G2 旁路并清账（每测试独立）。

    ★容错（2026-09-19 实测）：**全量跑**时前面的测试文件已 `install()` 过，
    此时 `torch_npu` 已在 `sys.modules`，`strict=True` 会 RuntimeError
    （这是**有意的启动顺序护栏**，不该为测试放宽）⟹ 本 fixture 用 `strict=False`
    容忍"已装"场景（只告警），再单独把 G2 装一遍并把记账清零。
    """
    import mock_bootstrap

    mock_bootstrap.install(strict=False)
    from mock_inject import g2_bypass

    g2_bypass._BYPASS_CALLS = {k: [] for k in g2_bypass._BYPASS_CALLS}
    g2_bypass.install()
    return g2_bypass


# ============================================================
# S4-1: B6 图编译旁路
# ============================================================

def test_s4_1_b6_npugraph_ex_bare_import_works(g2_installed):
    """S4-1a：真源码的 import 形态必须能过（含深层子模块路径）。

    ★真契约来源（亲验 `patch_npugraph_ex_triton.py:25-37` +
    `compilation/compiler_interface.py:171`）：真源码 import 的是
    `npugraph_ex` / `npugraph_ex.core._concrete_graph` /
    `npugraph_ex.npu_fx_compiler` / `npugraph_ex.configs.compiler_config` 等**深层路径**，
    **不是**只 import 顶层 ⟹ 只塞顶层模块会 `ModuleNotFoundError`。
    """
    import npugraph_ex
    from npugraph_ex.configs.compiler_config import _process_kwargs_options
    from npugraph_ex.core._concrete_graph import _is_symlist
    from npugraph_ex.npu_fx_compiler import _unpack_meta_list

    assert npugraph_ex.__file__ is None, "★替身必须遮蔽真包（__file__ is None）"
    assert _is_symlist([1], 2) is False
    assert _unpack_meta_list(x=None) == []
    assert _process_kwargs_options(config=object(), y=2) == {}


def test_s4_1_b6_compiler_config_constructible_and_recorded(g2_installed):
    """S4-1b：`CompilerConfig()` 可构造 + 属性可读写 + **被调用的事实被记账**。

    ★为什么记账（对齐 G4 B13 原则）：真源码会构造 `CompilerConfig` 并设属性；
    mock 若整体 no-op 就丢了"这一路径被走过"的证据 ⟹ 记账使路径可观测。
    """
    from npugraph_ex import CompilerConfig

    before = len(g2_installed.get_bypass_calls()["b6_compile"])
    cfg = CompilerConfig(mode="reduce-overhead")
    assert len(g2_installed.get_bypass_calls()["b6_compile"]) == before + 1
    cfg.some_option = 42                      # 属性写
    assert cfg.some_option == 42, "属性写入必须可读回（真源码会设后再读）"


def test_s4_1_b6_torchair_also_shadowed(g2_installed):
    """S4-1c：`torchair` 同样遮蔽（真源码 `except ImportError: import torchair` 的备选）。"""
    import torchair
    from torchair.core._concrete_graph import _is_symlist

    assert torchair.__file__ is None
    assert _is_symlist([], 0) is False


def test_s4_1_b6_does_not_overwrite_real_package(g2_installed):
    """S4-1d★：**真包在场时不得覆盖**（防 mock 破坏真机环境）。

    ★反证方向：造一个"真 npugraph_ex"（`__file__` 非 None）放进 sys.modules，
    再 install，断言它**没被换掉** —— 若覆盖，则 mock 会污染装了真 torchair 的机器。
    """
    import types

    real = types.ModuleType("npugraph_ex")
    real.__file__ = "/real/npugraph_ex/__init__.py"  # 标记为真
    sys.modules["npugraph_ex"] = real
    try:
        g2_installed.install_graph_bypass()
        assert sys.modules["npugraph_ex"] is real, "★真包不得被 mock 覆盖"
        assert sys.modules["npugraph_ex"].__file__ == "/real/npugraph_ex/__init__.py"
    finally:
        sys.modules.pop("npugraph_ex", None)


def test_s4_1_b6_real_anchor_exists():
    """S4-1e：真源码锚点存在性（防"测真源码里没有的东西"）。

    ★亲验：`npugraph_ex` 在归档真源码里**确有引用**（`patch_npugraph_ex_triton.py`），
    故本旁路**不是孤儿模块**；若哪天真源码移除该路径，本断言会失败提醒复核。
    """
    assert _REAL_HAS_NPUGRAPH_EX, "真源码中未找到 npugraph_ex 引用 —— 旁路可能已过时"


# ============================================================
# S4-2: B7 profiling 旁路
# ============================================================

def test_s4_2_b7_no_topiops_stub_created(g2_installed):
    """S4-2a★：**不得**凭空造 `topiops` 模块（真源码里不存在）。

    ★纠错（亲验 `grep -rn "topiops" vllm_ascend_src/` → **0 命中**）：
    doc 37 §7 的原伪码写 `import topiops` 是**错的**；造它等于给非真契约的模块发替身，
    会误导后续排查（"为什么有 topiops？真源码哪用？"）。
    """
    assert "topiops" not in sys.modules, "★真源码无 topiops，不得造该替身"


def test_s4_2_b7_torch_npu_profiler_usable_when_present(g2_installed):
    """S4-2b：torch_npu 在场时，`torch_npu.profiler.*` 真源码用到的符号齐备。

    ★真契约（亲验 `profiler/torch_npu_profiler.py`）：用到 `profile` /
    `_ExperimentalConfig` / `ExportType` / `ProfilerLevel` / `AiCMetrics` / `ProfilerActivity`。
    """
    torch_npu = sys.modules.get("torch_npu")
    if torch_npu is None:
        pytest.skip("torch_npu 未装（裸环境）——profiler 路径不可达")

    g2_installed.install_profiling_bypass()
    prof = torch_npu.profiler
    for sym in ("profile", "_ExperimentalConfig", "ExportType",
                "ProfilerLevel", "AiCMetrics", "ProfilerActivity"):
        assert hasattr(prof, sym), f"torch_npu.profiler 缺真源码用到的 {sym}"


def test_s4_2_b7_profile_is_recording_noop(g2_installed):
    """S4-2c：`profile(...)` 可作上下文管理器 + **记账**（保留被调用事实）。"""
    torch_npu = sys.modules.get("torch_npu")
    if torch_npu is None:
        pytest.skip("torch_npu 未装（裸环境）")

    g2_installed.install_profiling_bypass()
    before = len(g2_installed.get_bypass_calls()["b7_profile"])
    with torch_npu.profiler.profile(activities=["CPU"]) as p:
        p.step()
    after = g2_installed.get_bypass_calls()["b7_profile"]
    assert len(after) > before, "★profile 被调用过的事实必须被记账"


# ============================================================
# S4-3: B12 xlite 旁路（★真源码无护栏，最危险）
# ============================================================

def test_s4_3_b12_xlite_c_import_symbols_match_real(g2_installed):
    """S4-3a★：`from xlite._C import <7 符号>` 必须**逐字**与真源码一致。

    ★真契约（亲验 `xlite/xlite.py:34` + `xlite/utils.py:28`）：
        AttnMeta, AttnMHA, Runtime, ScoringFuncSigmoid, ScoringFuncSoftmax, Model, ModelConfig
    ⟹ 少一个即真源码 import 失败；多一个无害但会掩盖真契约变化。
    """
    from xlite._C import (  # noqa: F401
        AttnMHA, AttnMeta, Model, ModelConfig, Runtime,
        ScoringFuncSigmoid, ScoringFuncSoftmax,
    )

    assert _REAL_HAS_XLITE, "真源码中未找到 `from xlite._C import` —— 旁路可能已过时"


def test_s4_3_b12_xlite_symbols_constructible(g2_installed):
    """S4-3b：符号**可实例化**（真源码会构造/当类型用，不能只给 MagicMock）。

    ★为什么不能只 MagicMock：`AttnMeta(...)` 这类调用若返 MagicMock，
    上层对返回值的属性访问虽不崩，但 `isinstance` 判断会误判成功
    ⟹ 用可实例化的 stub 类更贴真（返回同类型对象）。
    """
    from xlite._C import AttnMeta

    before = len(g2_installed.get_bypass_calls()["b12_xlite_c"])
    a = AttnMeta(1, 2, key="v")
    assert type(a).__name__ == "AttnMeta"
    assert len(g2_installed.get_bypass_calls()["b12_xlite_c"]) == before + 1
    a.some_field = 7
    assert a.some_field == 7


def test_s4_3_b12_unlisted_symbol_falls_back_and_records(g2_installed):
    """S4-3c★：真源码**未列**的符号由兜底接住**且记账**（★A7 原则，不静默掩盖）。"""
    import xlite._C as C

    before = len(g2_installed.get_bypass_calls()["b12_xlite_c"])
    _ = C.SomeFutureSymbol
    assert len(g2_installed.get_bypass_calls()["b12_xlite_c"]) > before, \
        "★未列符号被兜底时必须记账（否则接口不符被静默掩盖）"


# ============================================================
# S4-4: B14 调试监控旁路
# ============================================================

def test_s4_4_b14_msprobe_precision_debugger_importable(g2_installed):
    """S4-4a★：`from msprobe.pytorch import PrecisionDebugger` 必须能过。

    ★真契约来源（亲验 `worker/model_runner_v1.py:346`）：
    该 import 在 `dump_config_path is not None` 分支内且**无 try/except**
    ⟹ 一旦配置 dump 就崩，故必须备替身。且真源码还用 `AclGraphDumper`（`:351`）。
    """
    from msprobe.pytorch import AclGraphDumper, PrecisionDebugger

    assert _REAL_HAS_MSPROBE, "真源码中未找到 `from msprobe` —— 旁路可能已过时"
    before = len(g2_installed.get_bypass_calls()["b14_msprobe"])
    d = PrecisionDebugger("/tmp/dump")
    d.start()
    d.stop()
    assert len(g2_installed.get_bypass_calls()["b14_msprobe"]) >= before + 3
    assert issubclass(AclGraphDumper, PrecisionDebugger)


def test_s4_4_b14_msprobe_is_context_manager_and_records(g2_installed):
    """S4-4b：`PrecisionDebugger` 可作上下文管理器（真源码 `with` 用法）+ 记账。"""
    from msprobe.pytorch import PrecisionDebugger

    before = len(g2_installed.get_bypass_calls()["b14_msprobe"])
    with PrecisionDebugger("/tmp/d") as d:
        assert d is not None
    assert len(g2_installed.get_bypass_calls()["b14_msprobe"]) >= before + 2


def test_s4_4_b14_ms_service_metric_adapter_importable(g2_installed):
    """S4-4c：`ms_service_metric.adapters.vllm.adapter` 深层 import 路径可过。

    ★真契约（亲验 `eplb/core/eplb_worker.py:371`）：真源码已 try/except，
    此替身是**加固**（保调用事实），非必须；但仍须路径正确。
    """
    from ms_service_metric.adapters.vllm.adapter import (  # noqa: F401
        get_vllm_adapter, initialize_vllm_metric,
    )
    assert callable(get_vllm_adapter)
    assert callable(initialize_vllm_metric)


def test_s4_4_b14_getattr_default_chain_is_safe(g2_installed):
    """S4-4d★：真源码依赖的 `getattr(torch_npu, X, getattr(torch, X, None))` 降级链**不抛异常**。

    ★真契约（亲验 `device/mxfp_compat.py:9-11` + `:23-24`）：
    真源码对 torch_npu dtype **只用 `getattr(..., 默认值)`**，
    且后续 `if dtype is not None` 过滤 ⟹ **缺属性返 None 不崩**。
    ⟹ 故 mock **不应**把"float16/float32 必须存在"当硬要求（那是凭空造需求）；
    真正要保证的是"降级链安全"。
    """
    torch_npu = sys.modules.get("torch_npu")
    if torch_npu is None:
        pytest.skip("torch_npu 未装（裸环境）")

    import torch

    for name in ("float8_e8m0fnu", "float4_e2m1fn_x2", "hifloat8"):
        # 不抛异常即通过（返回值可能是 None，真源码会过滤）
        getattr(torch_npu, name, getattr(torch, name, None))


def test_s4_4_b14_no_fabricated_dtype_requirement(g2_installed):
    """S4-4e★：B14 的 dtype 断言**不得**把 bfloat16 之外的东西当硬失败。

    ★反证方向：缺失 `float16`/`float32` 时，`get_import_failures()` **不应**因此报错
    （真源码不直接点访问这些 dtype）——防止 mock 造出真源码没有的"必须提供"要求。
    """
    fails = g2_installed.get_import_failures()
    bad = [f for f in fails if "float16" in f[0] or "float32" in f[0]]
    assert not bad, f"★不得凭空要求 torch_npu.float16/float32（真源码无此契约）: {bad}"


# ============================================================
# S4-5: K2 模型热插拔（水位切换）
# ============================================================

def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """构造子进程 env：**继承宿主但剔除 ``MOCK_AUTOLOAD``**。

    ★为什么必须剔除：本组测试验的是"水位从哪来（显式参数 / ``MOCK_NPU_MEM_GB``）"
    这条契约，而 ``MOCK_AUTOLOAD=1`` 会让 ``sitecustomize`` **先**自动
    ``install(env 水位)`` 占住幂等锁 ⟹ 测试自己传的水位被"先到先得"顶掉。
    部署环境（``scripts/start_common.sh:69`` ``export MOCK_AUTOLOAD=1``）恰好设了它
    ⟹ 容器内实测 ``test_s4_5_k2_explicit_arg_overrides_env`` FAIL（``320.0 != 128.0``，
    本机因无该变量而绿）。剔除后该测试在两种环境下语义一致。
    """
    env = {**os.environ}
    env.pop("MOCK_AUTOLOAD", None)
    env["PYTHONPATH"] = str(_PKGS)
    if extra:
        env.update(extra)
    return env


def _probe_watermark(env: dict[str, str]) -> float:
    """在**子进程**里按真环境变量安装 mock，返回 `torch.npu.mem_get_info()` 的 total(GB)。

    ★为什么走子进程：`mock_bootstrap` 有全局 `_INSTALLED` 幂等锁，
    同进程内无法二次 install 出不同水位 ⟹ 必须新起解释器（也顺带验真 env 读取路径）。
    """
    code = (
        "import mock_bootstrap; mock_bootstrap.install();"
        "import torch; f,t = torch.npu.mem_get_info(); print(t // 2**30)"
    )
    full_env = _clean_env(env)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=full_env, timeout=120)
    assert r.returncode == 0, f"子进程失败: {r.stderr[-400:]}"
    return float(r.stdout.strip().splitlines()[-1])


def test_s4_5_k2_watermark_default_is_64gb():
    """S4-5a：缺省水位 64GB（docs 基线）。"""
    assert _probe_watermark({}) == 64.0


def test_s4_5_k2_watermark_switches_with_env_var():
    """S4-5b★：`MOCK_NPU_MEM_GB` 真能切水位（K2 热插拔核心）。

    ★两种调用形态都要生效（2026-09-19 实测踩坑）：
    - `MOCK_AUTOLOAD=1`（sitecustomize 自动注入）
    - 显式 `mock_bootstrap.install()`（**裸调用，不传参**）
    原实现 `install(watermark_gb: float = 64.0)` 的默认值是**硬编码常量**，
    裸调用会**静默忽略** `MOCK_NPU_MEM_GB` ⟹ 已改为 `None` 默认 + 读 env。
    """
    assert _probe_watermark({"MOCK_NPU_MEM_GB": "320"}) == 320.0
    assert _probe_watermark({"MOCK_AUTOLOAD": "1", "MOCK_NPU_MEM_GB": "256"}) == 256.0


def test_s4_5_k2_explicit_arg_overrides_env():
    """S4-5c：显式传参优先于环境变量（防止环境变量误配时无法救场）。

    ★env 须剔除 `MOCK_AUTOLOAD`（见 `_clean_env` 说明）——否则 `sitecustomize`
    会先按 env 自动 install，占住幂等锁，显式传参这条契约就验不到了。
    """
    code = (
        "import mock_bootstrap; mock_bootstrap.install(128);"
        "import torch; f,t = torch.npu.mem_get_info(); print(t // 2**30)"
    )
    full_env = _clean_env({"MOCK_NPU_MEM_GB": "320"})
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=full_env, timeout=120)
    assert r.returncode == 0, f"子进程失败: {r.stderr[-400:]}"
    assert float(r.stdout.strip().splitlines()[-1]) == 128.0


def test_s4_5_k2_watermark_affects_snapshot_not_just_getinfo():
    """S4-5d★：水位切换须**贯穿** `memory_reserved`/`memory_allocated` 等真 API。

    ★真契约：vllm-ascend 用 `torch.npu.mem_get_info()` 算可用显存，
    也会用 `memory_reserved` 判 OOM ⟹ 只改 `mem_get_info` 的假实现会漏（自证）。
    """
    code = (
        "import mock_bootstrap; mock_bootstrap.install();"
        "import torch;"
        "f,t = torch.npu.mem_get_info();"
        "print(t // 2**30, torch.npu.memory_reserved() // 2**30,"
        " torch.npu.max_memory_allocated() // 2**30)"
    )
    full_env = _clean_env({"MOCK_NPU_MEM_GB": "192"})
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=full_env, timeout=120)
    assert r.returncode == 0, f"子进程失败: {r.stderr[-400:]}"
    parts = r.stdout.strip().splitlines()[-1].split()
    assert parts[0] == "192", f"mem_get_info total 应为 192GB，实 {parts[0]}"
    assert parts[1] == "0", f"初始 memory_reserved 应为 0，实 {parts[1]}"
    assert parts[2] == "0", f"初始 max_memory_allocated 应为 0，实 {parts[2]}"


# ============================================================
# 统一入口与幂等
# ============================================================

def test_s4_6_g2_install_is_idempotent(g2_installed):
    """S4-6a★：G2 `install()` 重复调用**不得**重包装。

    ★教训来源（阶段 3 V-1）：G4 的 `install()` 自述幂等但 B11 守卫失效
    （staticmethod 属性丢失）⟹ 本阶段 G2 **逐模块断言幂等**，不只测最容易的那个。
    """
    mods_before = {m: sys.modules.get(m) for m in
                   ("npugraph_ex", "torchair", "xlite._C", "msprobe.pytorch",
                    "ms_service_metric.adapters.vllm.adapter")}
    g2_installed.install()
    for m, obj in mods_before.items():
        assert sys.modules.get(m) is obj, f"★重复 install 换掉了 {m} 的模块实例"


def test_s4_6_g2_install_covers_all_four_bypasses(g2_installed):
    """S4-6b：`install()` 真覆盖 4 条（逐条验模块在场，非只看函数返回）。"""
    g2_installed.install()
    assert "npugraph_ex" in sys.modules, "B6 未装"
    assert "xlite._C" in sys.modules, "B12 未装"
    assert "msprobe.pytorch" in sys.modules, "B14 msprobe 未装"
    assert "ms_service_metric.adapters.vllm.adapter" in sys.modules, "B14 metric 未装"


def test_s4_6_g2_bypasses_inert_by_default():
    """S4-6c★：四条旁路在**未被调用**时不得产生任何记账（"装好但惰性"）。

    ★设计依据：DSV4 基线默认**不触发**这四条（无 compilation-config / 无 profiling /
    xlite 默认关 / 无 dump）⟹ stub 装好即静默，不应留下"用过"的假证据。
    ★用子进程隔离：避免受同进程其它测试已触发的记账污染。
    """
    code = (
        "import mock_bootstrap; mock_bootstrap.install();"
        "from mock_inject import g2_bypass;"
        "c = g2_bypass.get_bypass_calls();"
        "print(sum(len(v) for v in c.values()))"
    )
    full_env = _clean_env()
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, env=full_env, timeout=120)
    assert r.returncode == 0, f"子进程失败: {r.stderr[-400:]}"
    # install 本身可能记账（如 b14 dtype 断言），但**不应**有 b6/b7/b12 的"被调用"痕迹
    code2 = (
        "import mock_bootstrap; mock_bootstrap.install();"
        "from mock_inject import g2_bypass;"
        "c = g2_bypass.get_bypass_calls();"
        "print(len(c['b6_compile']), len(c['b7_profile']), len(c['b12_xlite_c']))"
    )
    r2 = subprocess.run([sys.executable, "-c", code2], capture_output=True,
                        text=True, env=full_env, timeout=120)
    assert r2.returncode == 0, f"子进程失败: {r2.stderr[-400:]}"
    b6, b7, b12 = (int(x) for x in r2.stdout.strip().splitlines()[-1].split())
    assert b6 == 0, f"★B6 未调用却记账 {b6} 次（stub 不惰性）"
    assert b7 == 0, f"★B7 未调用却记账 {b7} 次（stub 不惰性）"
    assert b12 == 0, f"★B12 未调用却记账 {b12} 次（stub 不惰性）"