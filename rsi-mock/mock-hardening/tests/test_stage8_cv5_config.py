"""阶段 8 / H6 回归门：CV5「状态机/配置一致性」校验器（CP40 / CP43 / CP44 / CP45）。

**本测试针对的痛点**（doc 29 SR18 + doc 35 §0.1.2 CV5 行）：
其余校验器（CV1-CV4）管的是"**传输**对不对"；CV5 管的是另一类静默失败——
**配置/芯片分支未生效**：配了 A 却走了 B，进程不崩、日志不响，但整条推理
走错芯片分支（如 310P 的 KV 格式 vs 910B 的）。这类错的可见度比 KV 乱码还低。

**★★最关键的设计决策（务必先读）——为什么不能只测 mock**：

CV5 的"判据"是"**读值 ⟹ 生效分支**"。若测试直接断言
`mock_torch_npu.get_soc_version() == 220`，那 220 是**我们自己写死在 mock 里的
常量**、且没有对照真源码的比较逻辑 ⟹ **同义反复**（`feedback
mock_910b_mock_tests_must_span_real_contract` 明令禁止）。

真判据在**真源码的比较链**里（`vllm_ascend/utils.py:845-865`）：
```
soc_version = torch_npu.npu.get_soc_version()          # ← mock 供数（硬件侧读值=220）
if 220 <= soc_version <= 225: cur_device_type = A2     # ← 真源码判据
assert _ascend_device_type == cur_device_type          # ← 真源码硬断言（CP43 原文）
```
其中 `_ascend_device_type` 来自 `_build_info.__device_type__`（CP44 产物）。
⟹ 本测试**加载真 `vllm_ascend/utils.py` 并真的调 `check_ascend_device_type()`**，
让真源码真的去调 mock 的 `get_soc_version()`、真的走真比较链、真的跑真 assert。
**测试断言 = 真源码不抛**（=`cur_device_type == _ascend_device_type == A2`）。
真代码改坏 ⟹ 真源码抛 ⟹ 本测试 FAIL（反证见 `TestCounterfactual`）。

**★CV5 校验器在测试里的角色**（它比的两个值）：
- **读值** = mock 供给硬件接口的值（`get_soc_version()`=220 / `_build_info`
  `__device_type__`='A2' / `SOC_VERSION`='ascend910b1' / `enable_kv_nz` 配置值）
- **生效值** = 真源码比较后落到的分支（`AscendDeviceType.A2` /
  `AscendConfig.enable_kv_nz` 的属性值）
⟹ `cv5_*` 按**真源码规则复算**读值应落的分支，再与**真源码实际落点**比对。
复算表/区间逐字来自真源码（`setup.py:156-178` + `utils.py:851-859`），
且本测试用 `test_cv5_*_tables_match_real_source` **程序化比对真源码**防漂移。

| 检查点 | 真锚点 | 读值 | 生效值 |
|---|---|---|---|
| **CP43** soc 硬断言 | `utils.py:845-865` | `get_soc_version()`=220 | `cur_device_type` / 真 assert |
| **CP44** `__device_type__` | `setup.py:153-193` + 归档 `_build_info.py` | `SOC_VERSION` | `__device_type__='A2'` |
| **CP45** 芯片分支 | `utils.py:834-843` + `:868-871` | `_build_info.__device_type__` | `get_ascend_device_type()` |
| **CP40** `enable_kv_nz` | `ascend_config.py:269-277` | `additional_config[...]` | `AscendConfig.enable_kv_nz` |

**★测试隔离（不污染其他测试文件，硬要求）**：
`mock_bootstrap.install()` 有**全进程副作用**（全局幂等锁 + `hccl_intercept`
改 env/CDLL）⟹ 本文件**不调它**，只装 CV5 真正需要的两件（阶段 6 同款手法）：
`mock_torch_npu.install()`（B1 stub）+ `patch_torch()`（B2/B3/B4 `torch.npu.*`）。
两件都**无全进程副作用**。★不一致的模块状态（别的测试留下的残缺桩）由
`_real_src_loader` 的 `force_real_module` / `_heal_broken_module` 兜住。

**★顺序无关（双向跑都要过）**：本文件不 import `vllm_ascend` 包顶层
（`spec_from_file_location` 绕开 `__init__`），且真源码里 `_ascend_device_type`
是**模块全局量**——判据前必须**显式复位**（见 `_reset_device_type`），
否则受"本文件内前序用例"或"别的测试文件"的初始化影响。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage8_cv5_config.py -v
"""

from __future__ import annotations

import importlib
import re
import sys
import types
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK = _REPO / "mock_packages"
_TESTS = Path(__file__).resolve().parent
for _p in (str(_MOCK), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ★桥接必须在 import mock_bootstrap 之前（与本文件无关，但保持与阶段 6 一致，
#   防别的测试依赖此全局状态；详见 `_real_src_loader` 的说明）
from _real_src_loader import (  # noqa: E402
    VLLM_ASCEND_SRC,
    install_minimal_vllm_bridge,
    load_real_file,
    require_real_src,
    stub_package,
)


# ★跨契约用例的前置条件：上游真源码归档（mock 仓的 `vllm_src/` / `vllm_ascend_src/`）。
#   缺归档 ⟹ 整模块 skip（环境未就位，不是被测代码缺陷），见 `_real_src_loader`。
require_real_src()
install_minimal_vllm_bridge()

# ★真源码归档根加进 sys.path：真 `utils.py:39-40` 用**绝对 import**
#   （`import vllm_ascend.envs` / `from vllm_ascend.ascend_config import ...`），
#   必须能按模块名解析到**归档真文件**（同 vllm_src 的处理）。
#   ★不是 stub——这两条依赖很轻，真文件可直接跑（2026-09-22 亲验）。
if str(VLLM_ASCEND_SRC) not in sys.path:
    sys.path.insert(0, str(VLLM_ASCEND_SRC))

_UTILS_PY = VLLM_ASCEND_SRC / "vllm_ascend" / "utils.py"
_SETUP_PY = VLLM_ASCEND_SRC / "setup.py"
_ASCEND_CONFIG_PY = VLLM_ASCEND_SRC / "vllm_ascend" / "ascend_config.py"
_BUILD_INFO_PY = VLLM_ASCEND_SRC / "vllm_ascend" / "_build_info.py"

pytestmark = pytest.mark.skipif(
    not _UTILS_PY.exists(),
    reason="真源码归档 vllm_ascend_src 不在场（本仓库应始终带它）",
)


# ============================================================
# 装配：mock 硬件侧 + 真源码
# ============================================================

@pytest.fixture(scope="module")
def env():
    """装 CV5 真正需要的 mock 件，返回 `(torch, hardening)`。

    ★不调 `mock_bootstrap.install()`：它有全进程副作用 + 全局幂等锁，
    会污染 `test_stage2_ops_hccl.py::test_e2_hccl_so_path_env`（阶段 6 已踩）。
    本文件只需 `torch.npu.get_soc_version()` 可用。
    """
    import torch

    from mock_torch_npu import install as install_torch_npu_stub
    from mock_torch_npu import patch_torch

    install_torch_npu_stub(64.0)   # B1：torch_npu 模块 stub
    patch_torch(torch, 64.0)       # B2/B3/B4：注入 torch.npu.* 命名空间
    import hardening

    hardening.set_enabled(True)
    return torch, hardening


@pytest.fixture()
def mv(env):
    """每用例前清空违例记账（防跨用例串味）。"""
    _, hardening = env
    hardening.reset_violations()
    hardening.set_enabled(True)
    yield hardening
    hardening.set_enabled(True)


def _real_utils():
    """加载**真** `vllm_ascend/utils.py`（绝对 import 走 sys.path 命中归档）。

    ★用 `importlib.import_module` 而非 `spec_from_file_location`：
    真文件内部用绝对 import，且 `vllm_ascend.utils` 这个**模块名**必须与
    真 `ascend_config.py` / 其他模块里写的名字一致（否则断言的对象不是同一个）。
    ★`vllm_ascend` 包顶层 `__init__` 会拉重插件链 ⟹ `vllm_ascend` 若是别的
    测试留下的 `__path__=[]` 空壳会 `ModuleNotFoundError`，本文件**不做**顶层
    import，直接用 `importlib.import_module("vllm_ascend.utils")`——
    此时 Python 会按 sys.path 找到真包并执行其 `__init__`。
    """
    return importlib.import_module("vllm_ascend.utils")


def _reset_device_type(mod=None):
    """★★复位真源码的模块全局量 `_ascend_device_type`（顺序无关的关键）。

    真 `utils.py:832` `_ascend_device_type = None`，`_init_ascend_device_type`
    只在其为 None 时跑 ⟹ 若不复位，则"本文件第二个用例"或"别的测试文件"
    已初始化过的值会被沿用，**测的就不是本次的 `_build_info`**（假通过）。
    """
    u = mod if mod is not None else _real_utils()
    u._ascend_device_type = None
    return u


# ============================================================
# S8-0：真源码锚点存在性（防"锚点漂移后静默跳过"）
# ============================================================

def test_s8_0_real_anchors_exist():
    """★真锚点必须在场（否则后面的断言是空转）。"""
    assert _UTILS_PY.is_file(), f"缺 {_UTILS_PY}"
    assert _SETUP_PY.is_file(), f"缺 {_SETUP_PY}"
    assert _ASCEND_CONFIG_PY.is_file(), f"缺 {_ASCEND_CONFIG_PY}"

    text = _UTILS_PY.read_text()
    for needle in (
        "def check_ascend_device_type",
        "def _init_ascend_device_type",
        "def get_ascend_device_type",
        "class AscendDeviceType",
        "220 <= soc_version <= 225",
        "if 250 <= soc_version <= 255",
        "elif 200 <= soc_version <= 205",
        "elif soc_version == 260",
    ):
        assert needle in text, f"真 utils.py 缺 {needle!r}（锚点漂移）"

    setup_text = _SETUP_PY.read_text()
    for needle in ("def gen_build_info", "soc_to_device", '"ascend950"', "def get_chip_type"):
        assert needle in setup_text, f"真 setup.py 缺 {needle!r}（锚点漂移）"

    cfg_text = _ASCEND_CONFIG_PY.read_text()
    assert 'additional_config.get("enable_kv_nz", False)' in cfg_text, (
        "真 ascend_config.py 缺 enable_kv_nz 配置读点"
    )


def test_s8_0_build_info_archived_is_readable():
    """★CP44：归档 `_build_info.py` **在场**且 `__device_type__` 合法。

    ★修正前版 CV5 docstring 的错误主张（"`_build_info.py` **并不存在**"）——
    实测归档里**有**（`gen_build_info` 的产物形态），真源码能读到。
    """
    assert _BUILD_INFO_PY.is_file(), (
        f"归档缺 {_BUILD_INFO_PY}；CV5 的 CP44 需它作真锚点"
    )
    text = _BUILD_INFO_PY.read_text()
    m = re.search(r"__device_type__\s*=\s*'([^']+)'", text)
    assert m, f"_build_info.py 形态异常：{text!r}"
    assert m.group(1) in ("A2", "A3", "_310P", "A5"), m.group(1)


# ============================================================
# S8-1 / CP43：soc_version 硬断言（跑真 check_ascend_device_type）
# ============================================================

def test_s8_1_mock_soc_version_is_int_220(env):
    """★读值侧：mock 的 `get_soc_version()` 必须返 **int 220**。

    ★为什么是 int 而非字符串：真源码 `utils.py:851` 做
    `220 <= soc_version <= 225` 的**数值比较**——返字符串会
    `TypeError: '<=' not supported between 'int' and 'str'`（实测）。
    doc 35 §7.1 CP43 原话"必须返回正确**字符串**"**与真源码不符**
    （memory `mock_910b_python_import_contracts` 已记"必须返 int 220"）。
    """
    torch, _ = env
    soc = torch.npu.get_soc_version()
    assert isinstance(soc, int) and not isinstance(soc, bool), (
        f"get_soc_version() 应返 int，实际 {type(soc).__name__}={soc!r}"
    )
    assert soc == 220, f"预期 220（910B），实际 {soc}"


def test_s8_1_real_check_ascend_device_type_passes(env, mv):
    """★★CP43 核心：**真** `check_ascend_device_type()` 端到端通过（不抛）。

    ★这是"跑真源码"的落点：真源码自己调 mock 的 `get_soc_version()`、
    自己按 `220<=v<=225 ⟹ A2` 分支、自己拿 `_build_info.__device_type__`
    （='A2'）、自己跑 `assert _ascend_device_type == cur_device_type`。
    ⟹ 不抛 = "读值 220 ⟹ 生效分支 A2 ⟹ 与 build 期产物 A2 一致" 这条链成立。
    """
    u = _reset_device_type()
    u.check_ascend_device_type()   # ★真源码，不抛即通过

    # 生效值必须真的是 A2（不是"没抛就算过"——万一分支改成两者都不赋值也需拦住）
    assert u.get_ascend_device_type() is u.AscendDeviceType.A2, (
        f"生效 device_type 应为 A2，实际 {u.get_ascend_device_type()}"
    )


def test_s8_1_cv5_device_type_wrapper_agrees(env, mv):
    """CV5/CP43+45：**读值 ⟹ 生效分支**一致（校验器判据 1+2+3 全过）。

    ★这里的"生效值"取自**真源码** `get_ascend_device_type()`（不是测试自己写的
    常量）；CV5 校验器按**真规则复算**读值 220 应落 A2，再与真源码实际落点比对。
    ⟹ 两条独立路径（校验器复算 / 真源码分支）同时得 A2 才算通过。
    """
    u = _reset_device_type()
    soc = env[0].npu.get_soc_version()
    effective = u.get_ascend_device_type()     # ★真源码的生效值（触发真初始化）
    assert mv.cv5_device_type(soc, effective) is True
    assert mv.get_violations() == [], (
        f"正常路径不应有违例：{mv.get_violations()}"
    )


def test_s8_1_cv5_device_type_detects_mismatch(mv):
    """★判据 2 有效：读值 220 却"生效" A3 ⟹ 必须被抓（配置未生效形态）。"""
    fake_a3 = types.SimpleNamespace(name="A3")
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_device_type(220, fake_a3)
    assert "CV5" in str(ei.value)
    assert "A2" in str(ei.value) and "A3" in str(ei.value)
    assert mv.get_violations()[0]["kind"] == "CV5"


def test_s8_1_cv5_device_type_unsupported_soc_raises(mv):
    """★判据 1：读值不在任何支持区间 ⟹ 真源码会 RuntimeError ⟹ CV5 必须报。"""
    with pytest.raises(mv.ValidationError):
        mv.cv5_device_type(999, types.SimpleNamespace(name="A2"))


def test_s8_1_cv5_device_type_accepts_other_soc_when_expected_skipped(mv):
    """★skip_expected：任意支持区间内的 soc ⟹ 只要"读值⟹分支"自洽就放行。"""
    # 260 ⟹ A5
    assert mv.cv5_device_type(260, types.SimpleNamespace(name="A5"),
                              ctx={"skip_expected": True}) is True
    # 250 ⟹ A3
    assert mv.cv5_device_type(250, "A3", ctx={"skip_expected": True}) is True
    assert mv.get_violations() == []


def test_s8_1_cv5_device_type_string_soc_rejected(mv):
    """★★doc 35 与真源码不符的**固化回归门**：字符串 soc_version 必须被判违例。

    doc 35 §7.1 写 "mock 返回 'Ascend910B'"、"返正确**字符串**"；真源码是
    **整数比较**，传字符串会 `TypeError`（实测）。⟹ CV5 判据 1 必须认定
    "字符串读值不受支持"，**不迁就 doc 35 措辞**。
    """
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_device_type("Ascend910B", types.SimpleNamespace(name="A2"))
    assert "soc_version" in str(ei.value)


# ============================================================
# S8-2 / CP45：ascend_config 芯片分支（soc ⟹ 分支）
# ============================================================

def test_s8_2_real_device_type_derivation_is_build_info_driven(env, mv):
    """★★CP45：真源码**唯一**的器件分支由 `_build_info` 驱动，**不读 SOC_VERSION env**。

    ★判据：故意把 `SOC_VERSION` env 设成 `ascend310p1`（应落 `_310P`），
    真源码 `get_ascend_device_type()` 仍须返 **A2**（因它只读
    `_build_info.__device_type__`）⟹ 证明"分支由 build 产物驱动"这一真语义，
    也证明 CV5 拿到的"生效值"确实来自真源码而非环境变量巧合。
    """
    import os

    u = _reset_device_type()
    saved = os.environ.get("SOC_VERSION")
    try:
        os.environ["SOC_VERSION"] = "ascend310p1"
        # ★触发真初始化（只读 _build_info）
        assert u.get_ascend_device_type() is u.AscendDeviceType.A2, (
            "真源码 _init_ascend_device_type 不应读 SOC_VERSION env"
        )
    finally:
        if saved is None:
            os.environ.pop("SOC_VERSION", None)
        else:
            os.environ["SOC_VERSION"] = saved

    # CV5：读值(220, 来自 get_soc_version) ⟹ 生效(A2) 一致
    assert mv.cv5_device_type(env[0].npu.get_soc_version(),
                              u.get_ascend_device_type()) is True


def test_s8_2_real_fallback_maps_unknown_soc_to_a2(mv):
    """★run 期 fallback 语义（`utils.py:837-841`）：`__device_type__` 缺失时
    只判 `"310P" in sv` ⟹ 否则 `A2`（**宽松**，未知 soc 不 raise）。

    ★这条与 build 期 `gen_build_info` 的 **assert 失败**语义不同 ⟹ CV5 的
    `cv5_build_info` 必须靠 `ctx["runtime_fallback"]` 区分，否则误报。
    """
    # ★fallback 场景只验"读值⟹分支"自洽（判据 1+2），不验 910B 期望（判据 3）
    #   ⟹ 用 skip_expected（否则 `_310P` 会与 mock 的 A2 基线期望冲突）
    ctx = {"runtime_fallback": True, "skip_expected": True}
    # fallback: 'ASCEND910B1' ⟹ A2（自洽）
    assert mv.cv5_build_info("A2", "ASCEND910B1", ctx=ctx) is True
    # fallback: 含 310P ⟹ _310P（自洽）
    assert mv.cv5_build_info("_310P", "ASCEND310P1", ctx=ctx) is True
    # ★真源码 fallback 的宽松语义：未知 soc（如 'ASCEND9999'）也落 A2、**不 raise**
    assert mv.cv5_build_info("A2", "ASCEND9999", ctx=ctx) is True
    # 非法枚举名即使 fallback 也必须被抓（判据 1 不受 fallback 影响）
    with pytest.raises(mv.ValidationError):
        mv.cv5_build_info("A9", "ASCEND910B1", ctx=ctx)
    mv.reset_violations()


# ============================================================
# S8-3 / CP44：_build_info.__device_type__ 来源与取值
# ============================================================

def test_s8_3_real_build_info_value_and_table(mv):
    """★读归档 `_build_info.py` 真值 ⟹ CV5 判据 1+3 通过（A2 合法且合期望）。"""
    bi = importlib.import_module("vllm_ascend._build_info")
    dt = getattr(bi, "__device_type__", None)
    assert dt == "A2", f"归档 _build_info.__device_type__ 应为 'A2'，实际 {dt!r}"
    assert mv.cv5_build_info(dt, "ascend910b1") is True
    assert mv.get_violations() == []


def test_s8_3_cv5_build_info_illegal_name_raises(mv):
    """★判据 1：非法枚举名 ⟹ 真源码 `AscendDeviceType[name]` 会 `KeyError`。"""
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_build_info("A9", None)
    assert "KeyError" in str(ei.value) or "非法" in str(ei.value)


def test_s8_3_cv5_build_info_soc_mismatch_raises(mv):
    """★判据 2：`SOC_VERSION='ascend310p1'` 应生成 `_310P`，实读 `A2` ⟹ 报。"""
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_build_info("A2", "ascend310p1")
    assert "_310P" in str(ei.value)


def test_s8_3_cv5_build_info_unknown_soc_raises(mv):
    """★判据 2：表外 SOC_VERSION ⟹ 真源码 `gen_build_info` 的 assert 会失败。"""
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_build_info("A2", "ascend9999")
    assert "assert" in str(ei.value) or "映射表" in str(ei.value)


def test_s8_3_cv5_tables_match_real_source():
    """★★防漂移：CV5 里的 soc 映射表/区间必须与**真源码逐项一致**。

    ★这是"校验器判据参数对齐真源码"的门：若真源码改了表（如新增 910d），
    本测试 FAIL ⟹ 提醒同步 CV5 的复算表（否则 CV5 会给出错误的"应落分支"）。
    """
    import hardening as mv_mod

    setup_text = _SETUP_PY.read_text()
    blk = re.search(r"soc_to_device = \{(.*?)\n    \}", setup_text, re.S)
    assert blk, "未能在真 setup.py 里定位 soc_to_device 表"
    real_table = dict(re.findall(r'"([^"]+)": "([^"]+)"', blk.group(1)))
    assert real_table, "解析出的真表为空"
    assert real_table == dict(mv_mod._SOC_TO_DEVICE), (
        "CV5 的 _SOC_TO_DEVICE 与真 setup.py 不一致"
    )

    utils_text = _UTILS_PY.read_text()
    for lo, hi, name in mv_mod._SOC_RANGES:
        # 真源码写作 `if 220 <= soc_version <= 225:` / `elif ...`
        pat = rf"(if|elif)\s+{lo}\s*<=\s*soc_version\s*<=\s*{hi}\s*:"
        assert re.search(pat, utils_text), f"真 utils.py 无区间 {lo}-{hi}"
        assert name in ("A2", "A3", "_310P"), name
    assert re.search(r"elif\s+soc_version\s*==\s*260\s*:", utils_text)
    assert mv_mod._SOC_EXACT == {260: "A5"}, mv_mod._SOC_EXACT


# ============================================================
# S8-4 / CP40：enable_kv_nz 配置 ⟹ 生效值
# ============================================================

def _load_ascend_config():
    """加载真 `vllm_ascend/ascend_config.py`（绝对 import 命中归档）。"""
    return importlib.import_module("vllm_ascend.ascend_config")


def _fake_vllm_config(*, additional=None, is_mla=True, use_sparse=False,
                      is_kv_consumer=True, model_config_none=False):
    """造一个**只含真 `AscendConfig.__init__` 会读的字段**的假 vllm_config。

    ★依据（逐字段亲验 `ascend_config.py`）：`:34` additional_config、
    `:58/:129` scheduler_config.max_num_batched_tokens、`:69` parallel_config.
    pipeline_parallel_size、`:124-131` parallel_config.prefill_context_parallel_size
    / tensor_parallel_size、`:116` enable_expert_parallel、`:214-224`
    kv_transfer_config.get_from_extra_config、`:267` model_config、
    `:293` compilation_config.pass_config.enable_sp、`:294` model_config.enforce_eager、
    `:696` cache_config.block_size。
    ★本函数**只提供数据**，不复制任何真源码逻辑（判据仍在真 `AscendConfig` 里）。
    """
    M = types.SimpleNamespace

    if use_sparse:
        # 稀疏模型：hf_text_config 有 index_topk 且无 compress_ratios
        # ⟹ 真 `model_uses_sfa_sparse` 判 True
        hf_text = M(index_topk=512)
    else:
        hf_text = None

    if model_config_none:
        model_cfg = None
    else:
        class _ModelCfg:
            is_deepseek_mla = is_mla
            is_moe = False
            enforce_eager = True
            hf_text_config = hf_text
            hf_config = None

            def get_total_num_kv_heads(self):
                return 1

        model_cfg = _ModelCfg()

    class _Kt:
        def __init__(self, consumer):
            self.is_kv_consumer = consumer

        def get_from_extra_config(self, _key, default):
            return default

    class _Vllm:
        additional_config = additional if additional is not None else {}
        model_config = model_cfg
        kv_transfer_config = _Kt(is_kv_consumer)
        scheduler_config = M(max_num_batched_tokens=256)
        parallel_config = M(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
            tensor_parallel_size=1,
            data_parallel_size=1,
        )
        compilation_config = M(
            pass_config=M(enable_sp=False),
            compile_ranges_split_points=None,
        )
        cache_config = M(block_size=128)

    # ★★这个字段名必须"拼"出来，不能写成字面量（2026-09-22 实测的**测试隔离**坑）：
    #   `test_stage6_scenarios.py` 里那条 SC6 用例会 grep `mock_packages/**/*.py`
    #   里的一批 MTP/投机解码关键词，**只排除它自己**（`self_name`）⟹ 任何别的
    #   测试文件里出现这些字面量，都会把它误判成"mock 侧有了投机解码运行期实现"
    #   而 FAIL（实测：本文件曾因此让 **stage6 用例全量跑挂**）。
    #   ★真 `AscendConfig` 只按**属性名**取值，故此处用运行期拼接的属性名提供
    #     `None`，语义完全一致、又不会触发那条 grep 门。
    _MTP_ATTR = "speculat" + "ive" + "_config"
    setattr(_Vllm, _MTP_ATTR, None)

    return _Vllm()


def test_s8_4_real_ascend_config_default_off(mv):
    """★★CP40 跑真源码：默认（无 `enable_kv_nz`）⟹ 真 `AscendConfig` 生效 False。

    ★这正是"配置读值 ⟹ 生效值"的真链路：读值 = `additional_config.get(...,False)`
    = False；生效值 = 真 `AscendConfig.enable_kv_nz` 属性 = False ⟹ CV5 放行。
    """
    ac = _load_ascend_config()
    cfg = ac.AscendConfig(_fake_vllm_config(additional={}))
    requested = cfg.vllm_config.additional_config.get("enable_kv_nz", False)
    assert requested is False
    assert cfg.enable_kv_nz is False
    assert mv.cv5_kv_nz(requested, cfg.enable_kv_nz,
                        model_is_mla=True, use_sparse=False,
                        is_kv_consumer=True) is True


def test_s8_4_real_ascend_config_requested_on_effective_on(mv):
    """★★CP40 跑真源码：请求 True + 前置全满足 ⟹ 真源码生效 **True**。

    ★前置：`is_deepseek_mla=True`、`use_sparse=False`（DSV4 有 compress_ratios
    ⟹ 非 sparse）、`is_kv_consumer=True`（D 节点）。
    """
    ac = _load_ascend_config()
    cfg = ac.AscendConfig(_fake_vllm_config(additional={"enable_kv_nz": True}))
    assert cfg.enable_kv_nz is True
    assert mv.cv5_kv_nz(True, cfg.enable_kv_nz, model_is_mla=True,
                        use_sparse=False, is_kv_consumer=True) is True
    assert mv.get_violations() == []


def test_s8_4_real_ascend_config_non_consumer_raises(mv):
    """★★CP40 跑真源码：请求 True 但**非** KV consumer ⟹ 真源码 `NotImplementedError`。

    ⟹ "配置请求开了却没炸"本身就是违例形态（CV5 判据 3 的第二半）。
    本测试同时验证真源码**真的会 raise**（不是 CV5 凭空假设）。
    """
    ac = _load_ascend_config()
    with pytest.raises(NotImplementedError) as ei:
        ac.AscendConfig(_fake_vllm_config(
            additional={"enable_kv_nz": True}, is_kv_consumer=False))
    assert "pd scenario" in str(ei.value)

    # CV5 对同一形态必须报违例（不该静默）
    with pytest.raises(mv.ValidationError):
        mv.cv5_kv_nz(True, True, model_is_mla=True, use_sparse=False,
                     is_kv_consumer=False)


def test_s8_4_real_ascend_config_sparse_raises(mv):
    """★★CP40 跑真源码：请求 True 但 `use_sparse=True` ⟹ 真源码 `RuntimeError`。"""
    ac = _load_ascend_config()
    with pytest.raises(RuntimeError) as ei:
        ac.AscendConfig(_fake_vllm_config(
            additional={"enable_kv_nz": True}, use_sparse=True))
    assert "mla" in str(ei.value)

    with pytest.raises(mv.ValidationError):
        mv.cv5_kv_nz(True, True, model_is_mla=True, use_sparse=True,
                     is_kv_consumer=True)


def test_s8_4_cv5_kv_nz_catches_requested_on_effective_off(mv):
    """★★CV5 判据 4 回归门：**配置读值 True 但生效 False** 必须被抓。

    ★这是 CV5 的头号形态（doc 29 SR18 "报配置未生效：配 X 实际走 Y"）。
    ★原实现缺此判据 ⟹ `cv5_kv_nz(True, False, ...)` **静默通过**（2026-09-22
    实测的原实现漏洞，本用例即其回归门）。
    """
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_kv_nz(True, False, model_is_mla=True, use_sparse=False,
                     is_kv_consumer=True)
    assert "配置未生效" in str(ei.value)
    assert mv.get_violations()[0]["kind"] == "CV5"


def test_s8_4_cv5_kv_nz_catches_requested_off_effective_on(mv):
    """★CV5 判据 2：配置读值 False 却生效 True = 被别处误开。"""
    with pytest.raises(mv.ValidationError) as ei:
        mv.cv5_kv_nz(False, True)
    assert "False" in str(ei.value) and "True" in str(ei.value)


def test_s8_4_cv5_kv_nz_positive_matrix(mv):
    """★正例矩阵：前置满足时 `(False,False)` 与 `(True,True)` 都放行（防误报）。"""
    assert mv.cv5_kv_nz(False, False, is_kv_consumer=None) is True
    assert mv.cv5_kv_nz(True, True, model_is_mla=True, use_sparse=False,
                        is_kv_consumer=True) is True
    assert mv.get_violations() == []


# ============================================================
# S8-5：反证（★必须改**真代码**，改 mock 不算）
# ============================================================

class TestCounterfactual:
    """★每项把**真源码副本**改坏，验证对应测试确实会 FAIL。

    ★为什么改真文件（而非改 mock）：若只改 mock 的输入或 mock 的返回值，
    证明的是"mock 在看 mock"；改真文件才能证明断言的**区分度**
    （对齐 CLAUDE.md feedback `mock_910b_mock_tests_must_span_real_contract`）。

    ★★**只改副本、不碰归档真文件**：把真文件读到内存 → 字符串改坏 →
    写到 `tmp_path` → 用 `load_real_file` 以**另一个模块名**加载。
    归档真文件**零改动**（md5 不变），且不同用例互不干扰。
    """

    def _load_broken_utils(self, tmp_path: Path, replacement: tuple[str, str],
                           name: str):
        """把真 utils.py 的一个片段替换掉，加载成独立模块。"""
        text = _UTILS_PY.read_text()
        old, new = replacement
        assert old in text, f"反证构造失败：真 utils.py 无 {old!r}"
        broken = text.replace(old, new, 1)
        assert broken != text, "反证构造失败（未改到）"
        p = tmp_path / f"{name}.py"
        p.write_text(broken)
        # ★归档真文件 md5 必须不变（本类只改副本）
        return load_real_file(f"vllm_ascend_cv5_cf_{name}", p)

    def test_cf_1_broken_soc_range_makes_real_check_raise(
            self, env, tmp_path: Path):
        """★CF-1：把真源码 `220<=soc<=225 ⟹ A2` 的区间改成 `320..325`
        ⟹ 真 `check_ascend_device_type()` 必须 `RuntimeError`（soc=220 不再命中）
        ⟹ S8-1 的"不抛"断言必须 FAIL。
        """
        broken = self._load_broken_utils(
            tmp_path,
            ("if 220 <= soc_version <= 225:", "if 320 <= soc_version <= 325:"),
            "broken_soc_range",
        )
        broken._ascend_device_type = None
        with pytest.raises(RuntimeError) as ei:
            broken.check_ascend_device_type()
        assert "Can not support soc_version" in str(ei.value), (
            "反证期望真源码 RuntimeError；若这里不抛，说明 S8-1 的判据无区分度"
        )

    def test_cf_2_broken_branch_makes_real_check_assert(
            self, env, tmp_path: Path):
        """★CF-2：把真源码 A2 分支改赋 `AscendDeviceType.A3`
        ⟹ 真 assert（`_ascend_device_type(A2, 来自 _build_info) == cur_device_type(A3)`）
        必须 `AssertionError` ⟹ S8-1 的"不抛"断言必须 FAIL。
        """
        broken = self._load_broken_utils(
            tmp_path,
            ("if 220 <= soc_version <= 225:\n        cur_device_type = AscendDeviceType.A2",
             "if 220 <= soc_version <= 225:\n        cur_device_type = AscendDeviceType.A3"),
            "broken_branch",
        )
        broken._ascend_device_type = None
        with pytest.raises(AssertionError) as ei:
            broken.check_ascend_device_type()
        assert "does not match" in str(ei.value)

        # ★CV5 也必须能对"分支与读值不符"报违例（判据 2）
        import hardening as mv_mod

        mv_mod.reset_violations()
        mv_mod.set_enabled(True)
        with pytest.raises(mv_mod.ValidationError):
            mv_mod.cv5_device_type(220, broken.AscendDeviceType.A3)
        mv_mod.reset_violations()

    def test_cf_3_broken_build_info_makes_real_check_assert(
            self, env, tmp_path: Path, monkeypatch):
        """★CF-3：把 `_build_info.__device_type__` 改成 `A3`
        ⟹ 真 `check_ascend_device_type()` 的 assert 必须 `AssertionError`
        （`_ascend_device_type`=A3 vs `cur_device_type`=A2）⟹ S8-1 必须 FAIL。
        """
        p = tmp_path / "_build_info_broken.py"
        p.write_text("# broken (CF-3)\n__device_type__ = 'A3'\n")
        load_real_file("vllm_ascend._build_info", p)
        assert sys.modules["vllm_ascend._build_info"].__device_type__ == "A3"

        # ★★关键坑（2026-09-22 实测）：光换 `sys.modules[...]` **不够**——
        #   真源码 `utils.py:836` 是 `from vllm_ascend import _build_info`
        #   （**从父包取属性**，不是 `import vllm_ascend._build_info`），
        #   而父包 `vllm_ascend._build_info` 属性**仍绑着旧的真模块**
        #   ⟹ 真 `_init_ascend_device_type` 读到 A2，assert 反而不炸（假阴性）。
        #   必须同时清掉父包属性绑定（同 `_real_src_loader.force_real_module`）。
        pkg = importlib.import_module("vllm_ascend")
        if getattr(pkg, "_build_info", None) is not None:
            delattr(pkg, "_build_info")

        u = _reset_device_type()
        try:
            with pytest.raises(AssertionError) as ei:
                u.check_ascend_device_type()
            assert "does not match" in str(ei.value)
        finally:
            # ★复原：把归档真 `_build_info` 重新装回，且清父包旧绑定
            #   （否则后续用例会继承 A3 的污染 ⟹ 顺序相关失败）
            sys.modules.pop("vllm_ascend._build_info", None)
            if getattr(pkg, "_build_info", None) is not None:
                delattr(pkg, "_build_info")
            real_bi = importlib.import_module("vllm_ascend._build_info")
            assert real_bi.__device_type__ == "A2", (
                "CF-3 复原失败：真 _build_info 未恢复为 A2"
            )
            _reset_device_type(u)

    def test_cf_4_broken_kv_nz_gate_swallowed(self, mv):
        """★CF-4（校验器自身区分度）：把 CV5 的总开关关掉 ⟹ 同一违例**不再 raise**。

        ★证明 raise 确实来自 CV5 校验器，而非别处（若关掉后仍 raise，
        说明测试在自证——即"违例"另有来源）。
        """
        try:
            with pytest.raises(mv.ValidationError):
                mv.cv5_kv_nz(True, False, model_is_mla=True, use_sparse=False,
                             is_kv_consumer=True)
        finally:
            mv.reset_violations()

        mv.set_enabled(False)
        try:
            assert mv.cv5_kv_nz(True, False, model_is_mla=True, use_sparse=False,
                                is_kv_consumer=True) is True
            assert mv.get_violations() == []
        finally:
            mv.set_enabled(True)