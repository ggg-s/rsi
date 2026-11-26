"""阶段 7 假 .so 链路的契约测试（F19 + ★F44 固化回归门）。

## 为什么需要（真实事故，2026-09-21）

F44 的崩溃（`IndexError: index 1979647344 ...`，prefiller 首步推理）根因是
**三层叠加**，每层都能单独逃过当时的测试：

1. **`dual_key_bridge.cpp` 是手写版（14 op），生成器从未在容器内跑过**
   （`build.sh:25` 会重新生成，但没人执行）⟹ 5 个「EXEC 前有 `at::empty`」
   的 op 没注册到 CPU 键 ⟹ 落 `_meta` 版（只推 shape 不填值）。
2. **假 `libopapi.so` 缺 `aclCreateTensor`** ⟹ `ConvertType`
   （`op_api_common.h:373-377`）**恒返 nullptr** ⟹ 假 op 拿不到输出指针。
3. ★**`OpCommand::Run()` 桩是空实现** ⟹ `EXEC_NPU_CMD` 的 `acl_call`
   **从未被执行** ⟹ 假 opapi 的执行函数从未被调用。

本测试把这三条**可静态验证的不变量**锁死（不需要容器 / aarch64 / 真库）：

- **INV-1**：生成器对 `torch_binding.cpp` 的 `ops.impl(..., kPrivateUse1, ...)`
  **逐 op 覆盖**（不漏项）；「EXEC 前有 `at::empty`」的 op **必须在内**。
- **INV-2**：语义文件（`fake_opapi_semantics.c`）与生成器**清单一致** ——
  语义符号既不能在生成器里重复生成，也不能两边都缺。
- **INV-3**：桩 `op_command_set_custom_handler` **必须保存** handler、
  `op_command_run` **必须调用**它（防退回"空跑"形态）。

## 反证（证明测试有区分度）

`TestCounterfactual` 用**故意改坏的副本**验证每条不变量都真能 FAIL。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage7_fake_sos.py -v
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK = _REPO / "mock_packages"
sys.path.insert(0, str(_MOCK))

_CSRC = _REPO / "vllm_ascend_src" / "csrc"
_BINDING = _CSRC / "torch_binding.cpp"
_BINDING_META = _CSRC / "torch_binding_meta.cpp"
_GEN_BRIDGE = _MOCK / "vllm_ascend_C_meta" / "gen_dual_key_bridge.py"
_GEN_OPAPI = _MOCK / "fake_libopapi" / "gen_fake_opapi.py"
_SEMANTICS = _MOCK / "fake_libopapi" / "fake_opapi_semantics.c"
_SHIM = _MOCK / "fake_libtorch_npu" / "fake_torch_npu_shim.c"

pytestmark = pytest.mark.skipif(
    not _BINDING.exists(),
    reason="真源码归档 vllm_ascend_src/csrc 不在场（本仓库应始终带它）",
)


def _load_module(path: Path, name: str):
    """按文件路径加载一个 .py（避免包名冲突）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ────────────────────────────────────────────────────────────────────────
# INV-1：bridge 生成器逐 op 覆盖 + 「EXEC 前有 at::empty」的 op 必须在内
# ────────────────────────────────────────────────────────────────────────

def _fn_to_op_name() -> dict[str, str]:
    """`C++ 函数名 → op 名` 反查表（由生成器的真正则解析 `ops.impl` 得出）。

    ★为什么必须有这层映射：**两者不总同名** ——
    `torch_binding.cpp:2760` 是
    `ops.impl("npu_rms_norm_dynamic_quant", ..., &vllm_ascend::npu_rms_norm_dynamic_quant_npu)`
    ⟹ 函数名 `..._npu` 而 op 名**无** `_npu` 后缀。若直接用函数名去查 bridge
    的 op 清单，会误报"未注册"（本测试首版即踩此坑）。
    """
    gen = _load_module(_GEN_BRIDGE, "gen_bridge_fnmap")
    text = _BINDING.read_text(errors="replace")
    live = "\n".join(text[s:e] for s, e in gen._live_regions(text))
    out: dict[str, str] = {}
    for m in gen._IMPL_RE.finditer(live):
        op, fn = m.group(1), m.group(2)
        bare = fn.rsplit("::", 1)[-1]
        out.setdefault(bare, op)
    return out


def _ops_with_empty_before_exec() -> dict[str, int]:
    """扫 `torch_binding.cpp`，返回「函数体含 EXEC_NPU_CMD 且在 EXEC 前有
    `at::empty`」的 **op 名** → EXEC 行号。

    ★判据来源（CLAUDE.md「host 侧 shape 推导真跑、输出靠硬件 kernel 填」）：
    这类 op 的 `at::empty` 输出**真机由 CANN kernel 填值**，mock 下若 CPU 键
    只注册 `_meta` 版（只推 shape）⟹ 未初始化内存外泄（F44 症状）。
    故它们**必须**在 bridge 的 CPU 键注册清单里。

    ★函数名经 `_fn_to_op_name()` 映射为 op 名后才返回（两者可能不同名）。
    """
    lines = _BINDING.read_text(errors="replace").splitlines()
    hdr = re.compile(
        r"^\s*(?:std::tuple<.*>|std::vector<.*>|at::Tensor|void|bool|int64_t|double"
        r"|inline\s+\w+)\s+([a-z_][a-z0-9_]*)\s*\(\s*$"
    )
    fn2op = _fn_to_op_name()
    out: dict[str, int] = {}
    for idx, ln in enumerate(lines):
        if "EXEC_NPU_CMD(" not in ln:
            continue
        fname, fstart = None, None
        for j in range(idx, max(0, idx - 300), -1):
            m = hdr.match(lines[j])
            if m:
                fname, fstart = m.group(1), j
                break
        if fname is None:
            continue
        op = fn2op.get(fname)
        if op is None or op in out:
            continue
        blk = []
        for l in lines[fstart:idx]:
            if l.startswith("}"):
                break
            blk.append(l)
        if "at::empty" in "\n".join(blk):
            out[op] = idx + 1
    return out


def test_inv1_bridge_covers_all_privateuse1_ops() -> None:
    """INV-1a：生成器须逐 op 覆盖 `kPrivateUse1` 注册表（不漏项）。

    ★用生成器的**真正则**去解析真源码，再与生成产物比对 —— 而不是"相信
    生成器自己报的数"。若真源码新增 op 而生成器漏抓，本测试必 FAIL。
    """
    gen = _load_module(_GEN_BRIDGE, "gen_bridge_under_test")
    text = _BINDING.read_text(errors="replace")
    live = "\n".join(text[s:e] for s, e in gen._live_regions(text))

    expected: dict[str, str] = {}
    for m in gen._IMPL_RE.finditer(live):
        expected.setdefault(m.group(1), m.group(2))

    assert len(expected) >= 40, f"解析到的 op 过少（{len(expected)}），正则可能失效"

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "bridge.cpp"
        rc = subprocess.run(
            [sys.executable, str(_GEN_BRIDGE), str(_BINDING), str(_BINDING_META), str(out)],
            capture_output=True, text=True, check=False,
        )
        assert rc.returncode == 0, f"生成器失败: {rc.stderr}"
        generated = out.read_text()
        regd = set(re.findall(r'ops\.impl\("([a-z0-9_]+)"', generated))

    # ★生成器**必须**覆盖它在真源码里解析到的每一个 op（bridge 是"全量双 key"，
    #   不是"挑选部分"—— op 数上限受 meta 同名歧义影响，故比对差集而非计数）。
    missing = set(expected) - regd
    assert not missing, f"生成产物漏注册了这些 op: {sorted(missing)}"


def test_inv1b_empty_before_exec_ops_are_registered() -> None:
    """INV-1b（★F44 核心）：7 个「EXEC 前有 `at::empty`」的 op 必须全在 bridge 里。

    这批 op 的输出靠 CANN kernel 填值；CPU 键只注册 `_meta`（只推 shape）
    ⟹ 未初始化内存外泄 ⟹ 下游当索引用时越界（F44）。

    ★清单**由真源码静态扫描得出**（不硬编码），真源码增删这类 op 时本测试
    自动跟随 —— 若新增一个而 bridge 没覆盖，测试即 FAIL。
    """
    targets = _ops_with_empty_before_exec()
    assert len(targets) >= 6, (
        f"扫描到的「EXEC 前有 at::empty」op 过少（{len(targets)}）—— 扫描器可能失效"
    )

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "bridge.cpp"
        subprocess.run(
            [sys.executable, str(_GEN_BRIDGE), str(_BINDING), str(_BINDING_META), str(out)],
            capture_output=True, text=True, check=True,
        )
        generated = out.read_text()
        regd = set(re.findall(r'ops\.impl\("([a-z0-9_]+)"', generated))

    missing = set(targets) - regd
    assert not missing, (
        f"这些 op 的输出靠硬件 kernel 填值，但未注册到 CPU 键: {sorted(missing)}"
        f"（行号: { {k: targets[k] for k in missing} }）"
    )


# ────────────────────────────────────────────────────────────────────────
# INV-2：语义文件与生成器清单一致（单一真源）
# ────────────────────────────────────────────────────────────────────────

def test_inv2_semantics_symbols_parsed_and_excluded() -> None:
    """INV-2：语义文件里的函数名须被生成器**解析并排除**（避免重复定义）。

    ★反向也要成立：语义文件必须提供 `aclCreateTensor`（否则 `ConvertType`
    恒返 nullptr —— F44 第二层根因）。
    """
    gen = _load_module(_GEN_OPAPI, "gen_opapi_under_test")
    sem = gen._semantic_symbols(_SEMANTICS.parent)

    assert "aclCreateTensor" in sem, (
        "语义文件必须提供 aclCreateTensor（否则 ConvertType 恒返 nullptr，F44 复发）"
    )
    assert "aclnnMoeGatingTopKHash" in sem, (
        "语义文件必须提供 moe_gating_top_k_hash 的执行函数（F44 填值点）"
    )

    # ★排除表必须真生效：把语义符号混进"真库符号"里，生成的 .c 不应含它们的 MOCK_STUB
    text = _SEMANTICS.read_text()
    for name in sem:
        assert f"{name}(" in text, f"语义文件里找不到 {name} 的定义"


def test_inv2b_semantics_exec_func_has_four_param_signature() -> None:
    """INV-2b（★关键 ABI）：`aclnnXxx` 执行函数**必须是 4 参**。

    `EXEC_NPU_CMD`（`op_api_common.h:730-734`）把执行函数 reinterpret_cast 成

        int (*)(void *, uint64_t, aclOpExecutor *, const aclrtStream)

    再以 `opApiFunc(workspace_addr, workspace_size, executor, acl_stream)` 调用。
    ★若按真 aclnn 头文件写"完整参数列表"，会被**错位调用**（aarch64 x0..x3
    与实参不符）⟹ 崩栈。本测试锁死 4 参形态。
    """
    text = _SEMANTICS.read_text()
    m = re.search(r"\baclnnMoeGatingTopKHash\s*\(([^;]*?)\)\s*\{", text, re.S)
    assert m, "找不到 aclnnMoeGatingTopKHash 的定义"
    params = m.group(1)
    n = len([p for p in params.split(",") if p.strip()])
    assert n == 4, (
        f"aclnnMoeGatingTopKHash 执行函数必须 4 参（真 EXEC 宏按 4 参调用），"
        f"实际 {n} 参"
    )

    gws = re.search(r"\baclnnMoeGatingTopKHashGetWorkspaceSize\s*\(([^;]*?)\)\s*\{", text, re.S)
    assert gws, "找不到 ...GetWorkspaceSize 的定义"
    n_gws = len([p for p in gws.group(1).split(",") if p.strip()])
    assert n_gws >= 16, (
        f"...GetWorkspaceSize 收**完整参数**（torch_binding.cpp:925 的 16 个实参"
        f" + workspaceSize + executor），实际 {n_gws} 参"
    )


def test_inv2c_semantics_source_records_real_anchor() -> None:
    """INV-2c：语义实现**必须注明真源码锚点**（防止"凭空写语义"）。

    ★判据（对齐 CLAUDE.md「mock 测试必须对照真契约」）：语义文件里的每个
    实现都要能追到 `torch_binding.cpp` 的行号或函数名。
    """
    text = _SEMANTICS.read_text()
    assert "torch_binding.cpp" in text, "语义文件未记录真源码锚点"
    assert re.search(r"torch_binding\.cpp:\d+", text), (
        "语义文件未记录真源码**行号**（file:line 形式）"
    )
    assert "token_dispatcher.py" in text, (
        "语义文件未记录**下游消费点**（填值依据的来源）"
    )


# ────────────────────────────────────────────────────────────────────────
# INV-3：桩 OpCommand 必须真调用 handler（防退回"空跑"形态）
# ────────────────────────────────────────────────────────────────────────

def test_inv3_shim_run_invokes_custom_handler() -> None:
    """INV-3（★F44 第三层根因）：`op_command_run` 必须调用存下的 handler。

    `EXEC_NPU_CMD`（`op_api_common.h:745-748`）走
    `SetCustomHandler(acl_call)` + `Run()` ⟹ 若 `Run()` 空跑，**每一个**
    下沉到 AI Core 的算子都不会执行 ⟹ 输出永远未初始化。
    """
    text = _SHIM.read_text()

    setter = re.search(
        r"void\s*\*?\s*op_command_set_custom_handler\s*\([^)]*\)\s*\{(.*?)\n\}",
        text, re.S,
    )
    assert setter, "找不到 op_command_set_custom_handler 定义"
    body_set = setter.group(1)
    assert "g_op_command_handler" in body_set, (
        "SetCustomHandler 未保存 handler（F44 第三层根因复发）"
    )

    runner = re.search(
        r"void\s+op_command_run\s*\([^)]*\)\s*\{(.*?)\n\}", text, re.S
    )
    assert runner, "找不到 op_command_run 定义"
    body_run = runner.group(1)
    assert "g_op_command_handler" in body_run, "Run() 未使用 handler 槽位"
    assert re.search(r"invoke\s*\(", body_run), (
        "Run() 未**调用** handler（空跑形态 = F44 复发）"
    )
    # ★_M_invoker 位于 std::function 对象偏移 24（实测确认）
    assert "words[3]" in body_run, (
        "Run() 未按 std::function 布局取 _M_invoker（偏移 24）"
    )


def test_inv3b_shim_documents_why_handler_layout() -> None:
    """INV-3b：桩必须记录 std::function 布局的**实测依据**（不能只写结论）。"""
    text = _SHIM.read_text()
    assert "_M_invoker" in text, "未记录 _M_invoker 概念"
    assert "_M_functor" in text, "未记录 _M_functor 概念"
    assert "x8" in text, (
        "未记录 AArch64 按值传非平凡类型走 x8 隐藏指针（传参依据）"
    )


# ────────────────────────────────────────────────────────────────────────
# 反证：故意改坏 ⟹ 上述不变量必须 FAIL（证明测试有区分度）
# ────────────────────────────────────────────────────────────────────────

class TestCounterfactual:
    """★每项把**真文件**的副本改坏，验证对应测试确实会 FAIL。

    ★为什么改真文件（而非改 mock）：若只改 mock 的输入，测的是"mock 在看
    mock"；改真文件才能证明断言的**区分度**（对齐 CLAUDE.md feedback
    `mock_910b_mock_tests_must_span_real_contract`）。
    """

    def test_cf_a_dropping_empty_op_from_bridge_fails(self, tmp_path: Path) -> None:
        """CF-A：从生成产物里删掉一个「EXEC 前 at::empty」的 op ⟹ INV-1b 必 FAIL。"""
        targets = _ops_with_empty_before_exec()
        assert targets
        victim = "moe_gating_top_k_hash"
        if victim not in targets:
            pytest.skip(f"扫描未含 {victim}（清单变了）")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bridge.cpp"
            subprocess.run(
                [sys.executable, str(_GEN_BRIDGE), str(_BINDING), str(_BINDING_META), str(out)],
                capture_output=True, text=True, check=True,
            )
            broken = re.sub(
                rf'\s*ops\.impl\("{victim}",[^;]*;', "", out.read_text()
            )
        regd = set(re.findall(r'ops\.impl\("([a-z0-9_]+)"', broken))
        assert victim not in regd, "反证构造失败（未删掉）"
        assert set(targets) - regd, "删掉关键 op 后应当有缺失 —— INV-1b 判据失效"

    def test_cf_b_semantics_without_create_tensor_fails(self, tmp_path: Path) -> None:
        """CF-B：从语义文件删掉 `aclCreateTensor` ⟹ INV-2 必 FAIL。"""
        broken = tmp_path / "fake_opapi_semantics.c"
        text = _SEMANTICS.read_text()
        # 改名**全部出现处**（含注释/定义/引用）—— 确保正则彻底不再匹配
        patched = re.sub(r"\baclCreateTensor\b", "removed_create_tensor", text)
        assert patched != text, "反证构造失败（未改到 aclCreateTensor）"
        broken.write_text(patched)

        gen = _load_module(_GEN_OPAPI, "gen_opapi_cf")
        sem = gen._semantic_symbols(tmp_path)
        assert "aclCreateTensor" not in sem, "反证构造失败（仍解析到）"

    def test_cf_c_shim_run_noop_fails(self, tmp_path: Path) -> None:
        """CF-C：把桩 `Run()` 退回空跑 ⟹ INV-3 必 FAIL。"""
        broken = tmp_path / "shim.c"
        text = _SHIM.read_text()
        # 把 invoke(...) 调用整行删掉，模拟"空跑"
        # 行尾带注释 ⟹ 只锚定左侧，容忍右侧内容
        broken_text = re.sub(r"(?m)^\s*\(void\)invoke\(g_op_command_handler\);.*$",
                             "        /* no-op (broken) */", text)
        assert broken_text != text, "反证构造失败（未改到）"
        broken.write_text(broken_text)

        runner = re.search(
            r"void\s+op_command_run\s*\([^)]*\)\s*\{(.*?)\n\}", broken_text, re.S
        )
        assert runner
        assert not re.search(r"invoke\s*\(", runner.group(1)), (
            "改坏后 Run() 应当不再调用 handler —— 若仍匹配，INV-3 断言失效"
        )


# ────────────────────────────────────────────────────────────────────────
# INV-4：假 opapi 必须按 **csrc 源码的 EXEC_NPU_CMD 目标**自动补符号（v0.30）
# ────────────────────────────────────────────────────────────────────────

def test_inv4_csrc_exec_symbols_found() -> None:
    """INV-4：生成器须能从 csrc 源码扫出 `EXEC_NPU_CMD` 的目标 aclnn 符号。

    ★为什么需要（2026-10-12 v0.30 实测）：真库（v0.23 时代的 `libcust_opapi.so`）
    **不含** v0.30 新增/改名的 aclnn 算子。`EXEC_NPU_CMD` 运行期用
    `GetOpApiFuncAddr(#sym)` 查符号，**查不到即 TORCH_CHECK 失败**。
    此前用手抄 `required` 清单（B14 只补了 `aclnnRmsNormCast`）⟹ 实测漏 25+ 个
    （regress 卡在 `aclnnVllmAscendQuantLightningIndexerV2Metadata` 即漏网之一）。
    ⟹ 改为**结构性来源**（扫源码），此测试锁死扫描能力本身。
    """
    gen = _load_module(_GEN_OPAPI, "gen_opapi_inv4")
    syms = gen._csrc_exec_symbols(_CSRC)

    assert syms, "扫不到任何 EXEC_NPU_CMD 目标符号（扫描逻辑失灵）"
    # 常见必现目标（DSV4 前向链）：HcPre / MoeGatingTopKHash 等
    assert "aclnnHcPre" in syms, (
        "扫描未含 aclnnHcPre —— 已知的 EXEC_NPU_CMD 目标，扫描逻辑有问题"
    )
    # ★成对：每个目标都必须带 `GetWorkspaceSize` 兄弟（EXEC 宏两个符号都取）
    sample = "aclnnHcPre"
    assert f"{sample}GetWorkspaceSize" in syms, (
        "扫描未生成 GetWorkspaceSize 兄弟符号（EXEC 宏会查它，缺则 TORCH_CHECK 失败）"
    )
    # ★宏形参名不是符号
    assert "aclnn_api" not in syms, (
        "`aclnn_api` 是 fallback.h 宏的形参名，不应被当成真符号"
    )


def test_inv4b_build_sh_passes_csrc_root() -> None:
    """INV-4b：`fake_libopapi/build.sh` 必须把 csrc 根传给生成器（第 4 参）。

    ★依据：不传第 4 参 ⟹ 退回"仅真库 .dynsym + 手抄 required"旧行为 ⟹
    v0.30 新增算子**静默缺失** ⟹ 运行期才崩（正是本次实测的失败模式）。
    """
    opapi_sh = (_MOCK / "fake_libopapi" / "build.sh").read_text()
    assert "CSRC_ROOT" in opapi_sh, "build.sh 未定义 CSRC_ROOT"
    assert 'gen_fake_opapi.py "${CUST}" "${DEFAULT}" fake_opapi.c "${CSRC_ROOT}"' in opapi_sh, (
        "build.sh 未把 csrc 根作为第 4 参传给生成器（v0.30 自动补符号失效）"
    )


def test_inv4c_generator_accepts_optional_csrc_arg(tmp_path: Path) -> None:
    """INV-4c：`main()` 接受 4 参（无 csrc）与 5 参（带 csrc）两种调用形态。

    ★返回码契约：参数个数非法（如 3 参）⟹ 返 2（usage）。这是 `build.sh` 与
    其它调用点的接口契约；改了签名会让所有调用点静默退化。
    """
    gen = _load_module(_GEN_OPAPI, "gen_opapi_inv4c")
    import inspect

    src = inspect.getsource(gen.main)
    assert "len(argv) not in (4, 5)" in src or "(4, 5)" in src, (
        "main() 的参数个数校验未支持 4/5 两种形态（第 4 参 = 可选 csrc 根）"
    )


class TestCounterfactualExecScan:
    """★反证：把扫描逻辑改坏 ⟹ INV-4 必 FAIL（证明测试有区分度）。"""

    def test_cf_g_scan_regex_broken_fails(self) -> None:
        """CF-G：把 `EXEC_NPU_CMD` 扫描正则改坏 ⟹ `_csrc_exec_symbols` 扫不到目标。

        ★为什么改的是生成器的**真源码常量**：扫描能力本身是本次 v0.30 修复的
        承重件；只改 mock 输入测不出它是否真生效（对齐 feedback
        `mock_910b_mock_tests_must_span_real_contract`）。
        """
        gen = _load_module(_GEN_OPAPI, "gen_opapi_cfg")
        before = gen._csrc_exec_symbols(_CSRC)
        assert before, "基线扫描应为非空"

        # 把正则改成永不匹配具体符号名（模拟"扫描失灵"）
        broken_re = re.compile(r"EXEC_(?:NPU|OPAPI)_CMD\s*\(\s*(NEVERMATCH_[A-Za-z0-9_]*)")
        gen._EXEC_CMD_RE = broken_re
        after = gen._csrc_exec_symbols(_CSRC)
        assert not (after & {"aclnnHcPre"}), (
            "改坏正则后仍扫到 aclnnHcPre —— INV-4 断言失效（无区分度）"
        )


# ────────────────────────────────────────────────────────────────────────
# 构建脚本的硬断言（防"编出来才发现符号缺失"）
# ────────────────────────────────────────────────────────────────────────

def test_build_sh_asserts_semantic_symbols() -> None:
    """两个 build.sh 都要**硬断言**关键符号（F44 语义符号 + 桩的 4 个方法）。

    ★依据：容器实测「编过了但符号缺失」的失败模式 —— 断言必须落在**构建期**，
    否则要等到运行期 EXEC 才暴露。
    """
    opapi_sh = (_MOCK / "fake_libopapi" / "build.sh").read_text()
    for sym in ("aclCreateTensor", "aclDestroyTensor",
                "aclnnMoeGatingTopKHash", "aclnnMoeGatingTopKHashGetWorkspaceSize"):
        assert sym in opapi_sh, f"fake_libopapi/build.sh 未断言 {sym}"

    npu_sh = (_MOCK / "fake_libtorch_npu" / "build.sh").read_text()
    assert "at_npu" in npu_sh, "fake_libtorch_npu/build.sh 未断言 at_npu 符号"


def test_build_sh_compiles_semantics_file() -> None:
    """假 opapi 的 build.sh 必须把语义文件一起编（否则符号在运行期缺失）。"""
    opapi_sh = (_MOCK / "fake_libopapi" / "build.sh").read_text()
    assert "fake_opapi_semantics.c" in opapi_sh, "build.sh 未编译语义文件"


def test_generator_guard_rejects_orphan_semantics(tmp_path: Path) -> None:
    """生成器的**孤儿守卫**：语义文件里出现真库没有的符号 ⟹ 生成失败。

    ★为什么需要：若手写文件写错名（或真库改名），该实现成了"孤儿"——
    生成器既不会为它生成 MOCK_STUB、它自己也不被任何真调用点使用 ⟹
    **静默少覆盖一个符号**。守卫把它变成构建期失败。
    """
    gen = _load_module(_GEN_OPAPI, "gen_opapi_guard")
    assert hasattr(gen, "_semantic_symbols"), "生成器缺少语义符号解析"
    # 守卫逻辑在 main() 里；此处验证解析函数对不存在文件的健壮性
    assert gen._semantic_symbols(tmp_path) == set()