"""层 L3 回归门：元素级取址层「异常可见性」（S6，`docs/50-32` §3.3 / `1x_34`/`1x_36`）。

**本测试针对的痛点**（`docs/50-32` §3.3 关键发现 2）：
mock 在 `torch.Tensor.data_ptr()` 上装了 hook（建 `_TENSOR_BY_ADDR` 注册表），但
**`tensor[k]` 元素级取址不经过 `data_ptr`** ⟹ 若某处用 `tensor[k]` 取出的标量当
**地址/块索引用**（间接寻址），越界与否**注册表看不到**（净新增 S6）。

**★★判据形态（诚实边界，SR19；`1x_36` A-1 决定性亲验）**：
**真 torch 在 `__getitem__` 内部先做边界检查并抛 `IndexError`**（实测
`torch.arange(5)[9]` → `IndexError`）⟹ "先调原 `__getitem__` 再判边界"的
**边界观测器结构性不可达**。故本层做的是**异常观测器**：
`try: ret = _orig(self,k) except IndexError: 记观测; raise` —— 捕获后**记一次账
再 re-raise**（保持真 torch 行为不变）。

★★**它不新增检测能力**（真 torch 已在报错）：价值 = "**把已有异常落盘**"，供
E2E/账本聚合（与 L1/L2 的"排障可见性"同族）。**弱于 L1、弱于 L2**。

**★★落点可达性（诚实边界）**：DSV4 默认路径上 D 源类**无实例**（真漏点全在
SFA / linear-attn，**均非 DSV4**）⟹ **无已知可触发路径**。本层为**未来模型变体预留**
（主人 2026-10-14 裁定 id:dd07y5）。
★★**E2E 实测形态（2026-10-15 真跑修正；旧写"L8c 恒 NA"已作废）**：因 L3 的
`_install_getitem_hook` **有"安装即心跳"点**（`triton_cpu_kernels.py:199-203`），worker 内
bootstrap 即写 `oob_l3_armed` ⟹ **E2E L8c 实判 PASS（非 NA）**。★**PASS 语义 = "异常
观测器已武装且本负载零越界"，不代表覆盖 DSV4 越界**（DSV4 无 D 源类实例）。

**下游判据接线**：L3 **只观测落盘**，判据在 `scripts/e2e_acceptance.sh` 的
**L8c 门**（读 `MOCK_OOB_L3_LEDGER` 三态：有 `oob_l3` ⟹ FAIL / 有 `oob_l3_armed`
心跳 ⟹ PASS / 皆无 ⟹ NA）。

**★★本文件"全绿"的边界（1x_36 对抗 B B-9，必读）**：本文件（含 2 反证）只证明
**"L3 记账链自身可用"**（越界 ⟹ 记账、开关关 ⟹ 零写入、心跳 ⟹ 武装可判），
**不证明** L3 在任何**真源码 path 上能触发** —— 因 DSV4 默认路径**无 D 源类实例**。
★★**E2E 实测形态（2026-10-15 真跑修正）**：E2E **L8c 实判 PASS**（因"安装即心跳"点
⟹ 见上文 §落点可达性），但该 PASS 仅代表 **hook 装上且工作正常**，**不代表覆盖 DSV4
越界** ⟹ **"单测全绿" ≠ "覆盖真缺陷"**，同理 **"L8c PASS" ≠ "真覆盖越界"**
（同 `feedback/mock_910b_mock_tests_must_span_real_contract`）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_oob_strict_l3.py -v
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from _real_src_loader import real_src_available, real_src_reason

# ★需要上游真源码归档的用例：缺归档则跳过（环境未就位，不是代码缺陷）
_REAL_SRC_SKIP = pytest.mark.skipif(not real_src_available(), reason=real_src_reason())

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_PKGS))


def _load_tck(monkeypatch, *, strict: bool):
    """加载/重载 tck，按需设开关（★重载以刷新模块级计数 + 复位 hook 标志）。"""
    if strict:
        monkeypatch.setenv("MOCK_OOB_STRICT", "1")
    else:
        monkeypatch.delenv("MOCK_OOB_STRICT", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_L3", raising=False)
    monkeypatch.delenv("MOCK_OOB_STRICT_VERBOSE", raising=False)
    monkeypatch.delenv("MOCK_OOB_L3_LEDGER", raising=False)
    import mock_torch_npu.triton_cpu_kernels as tck

    importlib.reload(tck)
    return tck


def _install(tck):
    """装上 L3 hook（直接调 `_install_getitem_hook`，绕开 triton 依赖）。"""
    tck._install_getitem_hook()


def _unwrap_getitem():
    """把 `torch.Tensor.__getitem__` 还原为真实现（去包装），并复位 hook 标志。

    ★为什么需要：`importlib.reload(tck)` **不会**还原 torch 上的包装（包装是
    torch 全局属性，且其闭包引用**旧模块**的 `_oob_l3_observe`）⟹ reload 后
    `_GETITEM_HOOK_INSTALLED` 置 False 但 torch 上仍是旧包装 ⟹ 再 `_install` 会
    因 `_mock_l3_wrapped=True` 跳过重包 ⟹ 计数落到**旧模块**全局 ⟹ 新模块计数恒 0。
    ⟹ 反证/还原段必须先显式拆包装。
    """
    import torch

    cur = torch.Tensor.__getitem__
    if getattr(cur, "_mock_l3_wrapped", False):
        torch.Tensor.__getitem__ = cur._orig


@pytest.fixture(autouse=True)
def _restore_getitem_after_file():
    """用例后把 `torch.Tensor.__getitem__` 还原回真实现（★防全局污染）。

    `torch.Tensor.__getitem__` 是**全局进程级**修改 ⟹ 必须还原，否则污染其它
    测试文件（对照 L2 的"不 reload"不同：本层改的是 torch 全局）。
    """
    import torch

    # 记录入前状态
    pre = torch.Tensor.__getitem__
    pre_was_wrapped = getattr(pre, "_mock_l3_wrapped", False)
    pre_orig = getattr(pre, "_orig", None)
    yield
    cur = torch.Tensor.__getitem__
    if getattr(cur, "_mock_l3_wrapped", False):
        # 还原到包装前的真实现
        torch.Tensor.__getitem__ = pre_orig if pre_orig is not None else cur._orig
    try:
        import mock_torch_npu.triton_cpu_kernels as tck
        tck.reset_oob_l3_count()
    except Exception:  # noqa: BLE001
        pass


def _torch():
    import torch

    return torch


# ---------------------------------------------------------------------------
# 形态钉死：元素级取址越界 ⟹ 异常被观测（且真 torch 行为不变）
# ---------------------------------------------------------------------------

def test_l3_int_oob_observed(monkeypatch):
    """int 单索引越界 ⟹ 观测 1 次，且 IndexError 照常抛（re-raise）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[9]
    assert tck.oob_l3_count() == 1, "越界异常未被观测"


def test_l3_reraise_preserved(monkeypatch):
    """★行为不变：包装后越界**仍抛 IndexError**（re-raise，不吞异常）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(3)
    raised = False
    try:
        a[10]
    except IndexError:
        raised = True
    assert raised, "包装吞掉了异常（违反'不改真 torch 行为'）"


def test_l3_legal_no_observation(monkeypatch):
    """合法取址（int 在界内）⟹ 零观测。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    _ = a[2]
    assert tck.oob_l3_count() == 0, "合法取址被误报"


def test_l3_negative_index_no_observation(monkeypatch):
    """★负索引 `a[-1]` 合法（从后数）⟹ 零观测（不误报）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    _ = a[-1]
    assert tck.oob_l3_count() == 0, "合法负索引被误报"


def test_l3_negative_oob_observed(monkeypatch):
    """负索引越界（`a[-9]` 越下界）⟹ 真 torch 抛 + 观测 1 次。

    ★`a[-9]` 的 `k` 是 int 且越界 ⟹ 观测（与 `a[-1]` 的区别 = 是否越界）。
    """
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[-9]
    assert tck.oob_l3_count() == 1


def test_l3_slice_no_observation(monkeypatch):
    """★slice 索引 `a[1:3]` ⟹ 返视图、不观测（1x_36 A-4：只判 int 单索引）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    _ = a[1:3]
    assert tck.oob_l3_count() == 0


def test_l3_advanced_index_no_observation(monkeypatch):
    """高级索引 `a[[0,2]]` ⟹ 不观测（非 int 单索引，按声明排除）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    _ = a[[0, 2]]
    assert tck.oob_l3_count() == 0


# ---------------------------------------------------------------------------
# 开关：默认关 ⟹ 零行为变化
# ---------------------------------------------------------------------------

def test_l3_disabled_no_observation(monkeypatch):
    """开关关 ⟹ 越界也不观测（零行为变化）。"""
    tck = _load_tck(monkeypatch, strict=False)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[9]
    assert tck.oob_l3_count() == 0


def test_l3_disabled_still_raises(monkeypatch):
    """★开关关 ⟹ 越界**照常抛**（观测层不影响真 torch 行为）。"""
    tck = _load_tck(monkeypatch, strict=False)
    _install(tck)
    torch = _torch()
    a = torch.arange(3)
    with pytest.raises(IndexError):
        a[9]


def test_l3_disabled_no_ledger_write(monkeypatch, tmp_path):
    """★防污染：开关关 ⟹ 连账本都不写（保持空）。"""
    led = tmp_path / "oob_l3.jsonl"
    led.write_text("")
    tck = _load_tck(monkeypatch, strict=False)
    monkeypatch.setenv("MOCK_OOB_L3_LEDGER", str(led))
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[9]
    assert led.read_text().strip() == "", "开关关时不应写任何记录"


# ---------------------------------------------------------------------------
# ★如实固化 A-1 结论：观测层**不新增检测能力**
# ---------------------------------------------------------------------------

def test_l3_does_not_add_detection_ability(monkeypatch):
    """★★如实固化：越界时**真 torch 自己是校验器** —— IndexError 必抛，
    观测层只是"记账"，**不是**它能抓越界（防后人误以为 L3 有承重检测）。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    # 真 torch 的校验独立于观测层：即使观测层被"关"，越界仍抛
    tck.reset_oob_l3_count()
    with pytest.raises(IndexError):
        a[9]
    # 观测层记到了，但"抛异常"这一步是真 torch 做的（观测层只记账）
    assert tck.oob_l3_count() == 1


# ---------------------------------------------------------------------------
# 账本 + 心跳（防假 PASS，同 L1/L2）
# ---------------------------------------------------------------------------

def test_l3_ledger_persisted(monkeypatch, tmp_path):
    """观测落盘到 MOCK_OOB_L3_LEDGER（含 1 行心跳 + N 行 oob_l3）。"""
    led = tmp_path / "oob_l3.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L3_LEDGER", str(led))
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    for _ in range(2):
        with pytest.raises(IndexError):
            a[9]
    assert led.exists(), "账本未落盘"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    oobs = [r for r in recs if r["event"] == "oob_l3"]
    arms = [r for r in recs if r["event"] == "oob_l3_armed"]
    assert len(oobs) == 2, f"期望 2 条 oob_l3，实得 {len(oobs)}"
    assert len(arms) == 1, f"期望恰好 1 条心跳，实得 {len(arms)}"


def test_l3_heartbeat_written_at_install_when_armed(monkeypatch, tmp_path):
    """★B-4：武装时**安装即写心跳** ⟹ 零越界负载也能判"已武装零越界"。

    对齐 L1 `_oob_l1_check` 每次判据写心跳的语义；若只在 `except IndexError`
    写心跳，则正常负载（零越界）永无心跳 ⟹ E2E 无法区分"已武装"与"未武装"。
    """
    led = tmp_path / "oob_l3.jsonl"
    tck = _load_tck(monkeypatch, strict=True)
    monkeypatch.setenv("MOCK_OOB_L3_LEDGER", str(led))
    _install(tck)  # ★只装，不制造越界
    assert led.exists(), "武装时安装应即写心跳"
    recs = [json.loads(ln) for ln in led.read_text().splitlines() if ln.strip()]
    assert len([r for r in recs if r["event"] == "oob_l3_armed"]) == 1, "缺武装心跳"
    assert not [r for r in recs if r["event"] == "oob_l3"], "零越界不应有 oob_l3"


def test_l3_numpy_int_index_observed(monkeypatch):
    """★B-5：`numpy.int64` 作索引越界 ⟹ 观测（`isinstance(k,int)` 对其为 False）。"""
    import numpy as np

    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[np.int64(9)]
    assert tck.oob_l3_count() == 1, "numpy.int64 越界索引未被观测（B-5 未修）"


def test_l3_tensor_scalar_index_observed(monkeypatch):
    """★B-5：0-dim `torch.Tensor` 作索引越界 ⟹ 观测。"""
    tck = _load_tck(monkeypatch, strict=True)
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[torch.tensor(9)]
    assert tck.oob_l3_count() == 1, "0-dim tensor 越界索引未被观测（B-5 未修）"


def test_l3_no_heartbeat_when_disarmed(monkeypatch, tmp_path):
    """★防假 PASS：开关关 ⟹ 连心跳都不写（账本保持空）。"""
    led = tmp_path / "oob_l3.jsonl"
    led.write_text("")
    tck = _load_tck(monkeypatch, strict=False)
    monkeypatch.setenv("MOCK_OOB_L3_LEDGER", str(led))
    _install(tck)
    torch = _torch()
    a = torch.arange(5)
    with pytest.raises(IndexError):
        a[9]
    assert led.read_text().strip() == "", "开关关时不应写任何记录（含心跳）"


# ---------------------------------------------------------------------------
# 反证：改坏 hook ⟹ 用例必须 FAIL（证明 hook 承重）
# ---------------------------------------------------------------------------

def _reverse_proof_mutate(old: str, new: str) -> None:
    """把 tck 源码精确替换（反证用）；调用方负责还原。"""
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    src = p.read_text()
    assert old in src, f"反证锚点在源码中不存在（行号漂移？）：{old!r}"
    p.write_text(src.replace(old, new, 1))


def test_cf_l3_1_disable_observe_would_miss(monkeypatch):
    """CF-L3-1：关掉异常观测调用 ⟹ 越界不被记账（证明观测点承重）。"""
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    bak = p.with_suffix(".py.l3bak")
    bak.write_text(p.read_text())
    try:
        _reverse_proof_mutate(
            "                _oob_l3_observe(",
            "                False and _oob_l3_observe(  # 反证",
        )
        tck = _load_tck(monkeypatch, strict=True)
        _unwrap_getitem()  # ★先拆旧包装，再装新模块的包装
        # ★reload 已复位计数；显式 reset 防 reload 假象（同 L1 B-4）
        _install(tck)
        tck.reset_oob_l3_count()
        torch = _torch()
        a = torch.arange(5)
        with pytest.raises(IndexError):
            a[9]
        assert tck.oob_l3_count() == 0, "反证未生效：关掉观测后仍记账"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    tck2 = _load_tck(monkeypatch, strict=True)
    _unwrap_getitem()
    _install(tck2)
    tck2.reset_oob_l3_count()
    a2 = _torch().arange(5)
    with pytest.raises(IndexError):
        a2[9]
    assert tck2.oob_l3_count() == 1, "还原后未恢复观测能力"


def test_cf_l3_2_disable_switch_gate_would_miss(monkeypatch):
    """CF-L3-2：把开关门控退化为"恒不进入" ⟹ 越界漏记（证明门控承重）。"""
    p = _PKGS / "mock_torch_npu" / "triton_cpu_kernels.py"
    bak = p.with_suffix(".py.l3bak2")
    bak.write_text(p.read_text())
    try:
        _reverse_proof_mutate(
            "        if not _OOB_GETITEM_ENABLED[0]:\n            return _orig_gi(self, k, *a, **kw)",
            "        if True:  # 反证：恒早退\n            return _orig_gi(self, k, *a, **kw)",
        )
        tck = _load_tck(monkeypatch, strict=True)
        _unwrap_getitem()
        _install(tck)
        tck.reset_oob_l3_count()
        a = _torch().arange(5)
        with pytest.raises(IndexError):
            a[9]
        assert tck.oob_l3_count() == 0, "反证未生效"
    finally:
        p.write_text(bak.read_text())
        bak.unlink()
    tck2 = _load_tck(monkeypatch, strict=True)
    _unwrap_getitem()
    _install(tck2)
    tck2.reset_oob_l3_count()
    a2 = _torch().arange(5)
    with pytest.raises(IndexError):
        a2[9]
    assert tck2.oob_l3_count() == 1, "还原后未恢复观测能力"


# ---------------------------------------------------------------------------
# ★v0.30 新增宿主静态断言（对抗 A A-2/A-5 判决落地，任务 #353）
#
# A-2：v0.30 新增 sfa_kv_offload/gdn/sparse_kv_offload 等**候选宿主**，但其
#   forward **非 DSV4 运行时路径** ⟹ L3 在 DSV4 部署下仍无触发实例。初稿曾用
#   `grep start_*.sh` 论证（范畴错误）；此处改**静态源码断言**钉死"可达性"事实，
#   防未来"gdn/sfa 悄悄进 DSV4 主链"导致 L3 预判失真。
# A-5：`gdn.py self_kv_cache` 是 **list**（索引 `[0]/[1]`）⟹ 走 list `__getitem__`，
#   **不触发** `torch.Tensor.__getitem__` ⟹ 非 L3 实例。
#
# ★为何用**静态源码断言**而非运行时：本机无 vllm ⟹ 无法 import 真模块；且这些
#   事实（"forward 非 DSV4"/"self_kv_cache 是 list"）本身是**源码结构属性**，
#   静态断言即可钉死（对齐 feedback `mock_tests_must_span_real_contract`：读真源码
#   写断言）。
# ---------------------------------------------------------------------------

_V023_ASC = _REPO / "vllm_ascend_src"
# ★B-3/B-6 修正：v0.30 路径**多来源兜底**（不再硬编码单一 `/tmp` 目录）：
#   ① 仓内归档 `_src_snapshots/v030/vllm_ascend_src.tgz`（稳定，来自 `ver_switch.sh` 快照）；
#   ② 已知的解包工作副本 `/tmp/v030_container_src_full/vllm_ascend_src`。
# 若两处都不可得 ⟹ 断言 **FAIL**（不再静默 continue，防"副本缺失即恒绿"假测试）。
_V030_TGZ = _REPO / "_src_snapshots" / "v030" / "vllm_ascend_src.tgz"
_V030_ASC_FALLBACKS = (
    Path("/tmp/v030_container_src_full/vllm_ascend_src"),
    Path("/tmp/v030_snap/vllm_ascend_src"),
)


def _extract_v030_from_tgz() -> Path | None:
    """从仓内 tgz 解出 v0.30 vllm_ascend_src 到 tmp 缓存（幂等）。不可得返 None。"""
    import tarfile

    if not _V030_TGZ.exists():
        return None
    dst = Path("/tmp/_oob_l3_v030_src_cache")
    marker = dst / "vllm_ascend_src" / "vllm_ascend"
    if marker.exists():
        return marker.parent
    try:
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(_V030_TGZ, "r:gz") as tf:
            tf.extractall(dst)
    except Exception:  # noqa: BLE001
        return None
    return marker.parent if marker.exists() else None


def _version_src_dir(ver: str) -> Path:
    """取某版本 vllm_ascend_src 目录；**不可得即 `pytest.fail`**（B-3：禁静默 continue）。

    Args:
        ver: ``"v023"`` 或 ``"v030"``。

    Returns:
        含 ``vllm_ascend/`` 子目录的 vllm_ascend_src 路径。
    """
    if ver == "v023":
        if (_V023_ASC / "vllm_ascend").exists():
            return _V023_ASC
        pytest.fail(f"v0.23 源码副本缺失：{_V023_ASC}（断言不可静默通过）")
    for p in _V030_ASC_FALLBACKS:
        if (p / "vllm_ascend").exists():
            return p
    ex = _extract_v030_from_tgz()
    if ex is not None:
        return ex
    pytest.fail(
        f"v0.30 源码副本缺失（已试 {[str(p) for p in _V030_ASC_FALLBACKS]} + tgz {_V030_TGZ}）"
        "（B-3：断言不可静默通过）"
    )


def _read_if_exists(p: Path) -> str | None:
    return p.read_text(encoding="utf-8") if p.exists() else None


def _dsv4_forward_files(src_dir: Path) -> list[Path]:
    """定位指定版本下的 **DSV4 前向源码文件**（★覆盖 `.py` 与**目录**两种形态）。

    判据（B-1 修正）：v0.23 的 DSV4 是 `models/deepseek_v4.py`（单文件），
    **v0.30 是目录 `models/deepseek_v4/`**（`model.py`/`mtp.py`/`...`）⟹ 旧 glob
    `**/models/deepseek_v4*.py` 对 v0.30 **命中 0**（空转假测试）。
    本函数同时收 `.py` 单文件与 `<dir>/*.py`（目录形态），并含 attention 侧 MLA 文件。
    """
    out: list[Path] = list(src_dir.glob("**/models/deepseek_v4*.py"))
    for d in src_dir.glob("**/models/deepseek_v4"):
        if d.is_dir():
            out.extend(sorted(d.glob("*.py")))
    # attention 侧：v0.23 用 `attention/mla_attention.py`；v0.30 用 `attention/mla_v1.py`
    for pat in ("**/attention/mla_attention.py", "**/attention/mla_v1.py"):
        out.extend(src_dir.glob(pat))
    # 去重保序
    seen: set[Path] = set()
    uniq: list[Path] = []
    for f in out:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq


@_REAL_SRC_SKIP
def test_a5_gdn_self_kv_cache_is_list_not_tensor_index():
    """A-5：`gdn.py self_kv_cache[k]` 是 **list 索引**，非 `torch.Tensor.__getitem__`。

    判据（读真源码）：`self_kv_cache = self.kv_cache` + `self_kv_cache[0]`/`[1]`
    连续整数下标 ⟹ 是 list/tuple ⟹ L3 hook（钩 `torch.Tensor.__getitem__`）看不到。
    ★v0.23 与 v0.30 两版都须满足（此形态非 v0.30 特有）。
    """
    for ver in ("v023", "v030"):
        base = _version_src_dir(ver)  # ★缺失即 fail（B-3）
        src = _read_if_exists(base / "vllm_ascend" / "ops" / "gdn.py")
        assert src is not None, f"{ver}: gdn.py 缺失（{base}）"
        assert "self_kv_cache = self.kv_cache" in src, f"{ver}: gdn self_kv_cache 赋值缺失（契约变）"
        # ★是 list 索引而非张量索引：`self_kv_cache[0]` / `self_kv_cache[1]` 整数下标
        assert "self_kv_cache[0]" in src or "self_kv_cache[1]" in src, (
            f"{ver}: gdn self_kv_cache 未见 list 整数下标"
        )


@_REAL_SRC_SKIP
def test_a2_v030_new_hosts_not_on_dsv4_forward_path():
    """A-2：v0.30 新增候选宿主（sfa/gdn/sparse）**非 DSV4 前向路径**。

    判据：这些模块的**模型归属**是 SFA / linear-attn(Qwen3-Next) / sparse-kv，
    **DSV4 的 forward 不调用其内核**。静态断言：两版 DSV4 主链文件（`models/deepseek_v4*`
    + attention 侧 MLA）**不 import** 这些宿主模块（若未来 import ⟹ 断言 FAIL ⟹ 提示重审）。
    ★注意：`patch_qwen3_5.py` **模块级 import gdn** 是**进程级副作用**（非 DSV4 前向），
    故本断言只查"DSV4 模型文件是否 import 这些宿主"，不查 patch 包。
    ★★B-1 修正：v0.30 的 DSV4 是**目录** `models/deepseek_v4/`（非单文件）⟹ 用
    `_dsv4_forward_files` 同时覆盖 `.py` 与目录形态；且**每版都必须命中文件**（禁空转）。
    """
    import re

    # ★B-2 修正：marker 由"点号字面串"改为**模块名正则**，覆盖
    #   `from ...ops.gdn import` / `from ...ops import gdn` / `import ...ops.gdn as g` 等形态。
    host_pat = re.compile(
        r"(?:from\s+[\w.]*ops\s+import\s+(?:\w+\s*,\s*)*(?:gdn|sfa_kv_offload|sparse_kv_offload)\b"
        r"|(?:from|import)\s+[\w.]*ops\.(?:gdn|sfa_kv_offload|sparse_kv_offload)\b)"
    )
    for ver in ("v023", "v030"):
        base = _version_src_dir(ver)  # ★缺失即 fail（B-3）
        files = _dsv4_forward_files(base)
        assert files, f"{ver}: DSV4 前向文件**命中 0**（glob 形态与真源码不符 ⟹ 断言空转）"
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="replace")
            m = host_pat.search(txt)
            assert m is None, (
                f"{ver}: {f.name} 意外 import 了 L3 候选宿主 {m.group(0)!r}"
                "（DSV4 前向路径变了，须重审 L3 可达性）"
            )


@_REAL_SRC_SKIP
def test_a2_gdn_imported_at_module_level_in_patch_worker():
    """A-2 补：确认 `patch_qwen3_5.py` **模块级** import gdn（进程级副作用，两版同）。

    ★这不是"缺陷"，而是记录"gdn 模块**会被 import** 但其 forward 非 DSV4"这一事实，
    防止把"能 import"与"会执行 forward"混淆（初稿范畴错误的根源）。
    """
    for ver in ("v023", "v030"):
        base = _version_src_dir(ver)  # ★缺失即 fail（B-3）
        p = base / "vllm_ascend" / "patch" / "worker" / "patch_qwen3_5.py"
        src = _read_if_exists(p)
        assert src is not None, f"{ver}: patch_qwen3_5.py 缺失（{p}）"
        assert "from vllm_ascend.ops.gdn import" in src, (
            f"{ver}: patch_qwen3_5 未模块级 import gdn（契约变，须重审 A-2 论证）"
        )
