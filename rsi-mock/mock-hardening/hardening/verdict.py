"""阶段 6 / J2：两门判据装配（`verdict()`）+ 多进程聚合。

**背景（doc 31 §9 / SR10 / SR15 / SR18）**：mock 的功能正确性判据**不是"跑完不崩"**，
而是**两个门**：

| 门 | 判据 | 依据 | 目的 |
|---|---|---|---|
| **门①** | **调用计数** == 源码静态推导的**预期值** | SR15 + C13（"执行次数也必须和硬件一样"） | 防"路径走对但**次数不对**"（如某层少跑一次 KV 传输） |
| **门②** | **校验器零违例** | SR18 + `hardening` | 防"次数对但**数据错**"（乱码） |

`PASS ⟺ 门① AND 门②`。

**★两道门的互补性（不是重复）**：
- 只做门② ⟹ 漏"该调没调"（乱码校验器只审**发生了的**传输）
- 只做门① ⟹ 漏"次数对但搬错块"（计数相同、数据串位）
⟹ **必须两道都过**。

**★★门① 的预期值从哪来（关键设计，对齐 feedback
`mock_910b_no_199_baseline_compare`）**：
**不由本模块写死**，而由**调用方从真源码静态推导**后传入：

```python
# 例：真源码 `model_runner_v1.py` 对每层调一次 batch_transfer，
#      #  DSV4 `num_hidden_layers=43` ⟹ 预期 43 次
expected = {"swap_blocks_batch": 43}
verdict(expected)
```

★**为什么必须"外传"而不是"内置"**：预期值依赖**当次跑的模型配置**
（层数 / TP / chunk 数），写死在判据模块里 ⟹ 换模型即失效，
且会退化成"拿 mock 验 mock 自身"（用实测值当预期值，永远 PASS）。

**多进程（SR18-Q3）**：门② **每进程各自判定**，任一进程违例 = **全局失败**。
本模块提供 `aggregate()` 汇总多 worker 的 `verdict()` 结果。

用法：
```python
from hardening.verdict import verdict, aggregate, counts_from_ledger
# 单进程
r = verdict({"swap_blocks_batch": 43}, ledger=read_ledger())
assert r.passed, r.render()
# 多进程（各 worker 结果汇总）
r = aggregate([worker0_verdict, worker1_verdict])
```
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "GateResult",
    "Verdict",
    "counts_from_ledger",
    "verdict",
    "aggregate",
    "write_verdict",
    "read_verdict",
]


# ============================================================
# 数据结构
# ============================================================

@dataclass
class GateResult:
    """单道门的结果。"""

    name: str
    passed: bool
    detail: str = ""

    def render(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"[{mark}] 门{self.name}: {self.detail}"


@dataclass
class Verdict:
    """两门合成结果（`render()` 可直接打印进报告）。"""

    gate1: GateResult
    gate2: GateResult
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """`PASS ⟺ 门① AND 门②`（SR10）。"""
        return self.gate1.passed and self.gate2.passed

    @property
    def code(self) -> str:
        """真源码风格的单一判决码（便于脚本判定）。"""
        if not self.gate1.passed:
            return "FAIL(门①未过)"
        if not self.gate2.passed:
            return "FAIL(门②违例)"
        return "PASS"

    def render(self) -> str:
        lines = [
            f"===== VERDICT: {self.code} =====",
            self.gate1.render(),
            self.gate2.render(),
        ]
        for k, v in self.extra.items():
            lines.append(f"    {k}: {v}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "passed": self.passed,
            "gate1": {"passed": self.gate1.passed, "detail": self.gate1.detail},
            "gate2": {"passed": self.gate2.passed, "detail": self.gate2.detail},
            "extra": dict(self.extra),
        }


# ============================================================
# 门①：调用计数
# ============================================================

def counts_from_ledger(ledger: Iterable[dict] | None = None) -> dict[str, int]:
    """把 `p4_ops.read_ledger()` 的事件列表聚合成 **op -> 调用次数**。

    ★口径（对齐真契约，不是随手定的）：

    | 账本字段 | 聚合方式 | 依据 |
    |---|---|---|
    | `op` | 计 **1 次调用**（不管批量大小） | 真源码每次 op 调用算一次 |
    | `n`（批量条目数） | 另存为 `"<op>#items"` | 真源码 `swap_blocks_batch` 内部按 `n` 循环 |
    | `total_bytes` | 另存为 `"<op>#bytes"` | SR15 的"字节量一致" |

    ★为什么把 `#items` / `#bytes` **分开记**：门① 判"**调用次数**"（路径走没走），
    字节/条目数属**内容量**（走对了但量不对 = 另类缺陷）。两者分开才能定位问题。

    Args:
        ledger: `p4_ops.read_ledger()` 的返回；``None`` 时自行读取。

    Returns:
        `{"swap_blocks_batch": 43, "swap_blocks_batch#items": 86, ...}`
    """
    if ledger is None:
        try:
            from mock_torch_npu.p4_ops import read_ledger  # type: ignore

            ledger = read_ledger()
        except (ImportError, AttributeError):
            ledger = []

    counts: dict[str, int] = {}
    for ev in ledger or []:
        op = str(ev.get("op", "?"))
        counts[op] = counts.get(op, 0) + 1
        n = ev.get("n")
        if isinstance(n, int):
            key = f"{op}#items"
            counts[key] = counts.get(key, 0) + int(n)
        tb = ev.get("total_bytes")
        if isinstance(tb, int):
            key = f"{op}#bytes"
            counts[key] = counts.get(key, 0) + int(tb)
    return counts


def _gate1(expected: dict[str, int] | None,
           actual: dict[str, int]) -> GateResult:
    """门①：逐键比对（**双向**：少了、多了都算失败）。

    ★为什么"多调"也算失败：SR15 要求"执行次数和硬件一样"。
    多调 ⟹ 走了真机不会走的路径（如重复传输）⟹ 代码路径一致性被破坏。
    """
    if expected is None:
        # ★无预期值 ⟹ **门①不生效**，但必须显式标注（不许静默算过）
        return GateResult(
            "①", False,
            "未提供预期值（expected=None）⟹ 门①不可判。"
            "★必须由调用方从源码静态推导后传入（不许省略）",
        )

    missing = {k: v for k, v in expected.items() if actual.get(k, 0) != v}
    unexpected = {k: v for k, v in actual.items()
                  if k not in expected and not k.endswith(("#items", "#bytes"))}

    if not missing and not unexpected:
        return GateResult("①", True, f"调用计数全匹配（{len(expected)} 项）")

    parts: list[str] = []
    if missing:
        parts.append("不符: " + ", ".join(
            f"{k} 实{actual.get(k, 0)}/应{v}" for k, v in sorted(missing.items())))
    if unexpected:
        parts.append("多余: " + ", ".join(
            f"{k}={v}" for k, v in sorted(unexpected.items())))
    return GateResult("①", False, "；".join(parts))


# ============================================================
# 门②：校验器零违例
# ============================================================

def _gate2(validator_module: Any = None,
           allow_disabled: bool = False) -> GateResult:
    """门②：`hardening` 零违例。

    ★**两道保险**（防"门②被悄悄关掉后仍报 PASS"）：
    1. 若校验器**未启用**（`is_enabled()` 为假）⟹ 门②**不可判**
       —— 除非调用方显式 `allow_disabled=True`（用于反证测试）。
       ★这是关键：校验器关掉后 `get_violations()` 必然为空，
       若就此判 PASS ⟹ **门②形同虚设**（反证测试会因此失效）。
    2. 有违例 ⟹ 列出**前 3 条**（含 kind + 详情），便于定位。

    Args:
        validator_module: `hardening` 模块；``None`` 时自行 import。
        allow_disabled: 反证测试专用——允许在校验器关闭时判门②。

    Returns:
        `GateResult`。
    """
    if validator_module is None:
        try:
            import hardening as validator_module  # type: ignore
        except ImportError as e:  # pragma: no cover - 环境缺包
            return GateResult("②", False, f"无法 import hardening: {e}")

    try:
        enabled = validator_module.is_enabled()
    except AttributeError:
        enabled = True  # 旧版本无此 API ⟹ 乐观视为启用

    if not enabled and not allow_disabled:
        return GateResult(
            "②", False,
            "校验器**未启用** ⟹ 门②不可判（禁把'关掉校验器'当 PASS）",
        )

    violations = list(validator_module.get_violations())
    if not violations:
        return GateResult("②", True, "零违例")

    head = "; ".join(
        f"[{v.get('kind')}] {v.get('detail')}" for v in violations[:3])
    more = f"（共 {len(violations)} 条，仅列前 3）" if len(violations) > 3 else ""
    return GateResult("②", False, f"{head}{more}")


# ============================================================
# 合成
# ============================================================

def verdict(expected: dict[str, int] | None,
            ledger: Iterable[dict] | None = None,
            *,
            validator_module: Any = None,
            allow_disabled_validator: bool = False,
            scenario: str | None = None,
            extra: dict[str, Any] | None = None) -> Verdict:
    """跑两道门，返回合成判决（**阶段 6 出口 S6-5 的核心 API**）。

    Args:
        expected: **门① 的预期调用计数**（`{"op": 次数}`）。★由调用方从
            真源码静态推导；``None`` ⟹ 门①判 FAIL（不许省略，见 `_gate1`）。
        ledger: 调用账本（`p4_ops.read_ledger()`）；``None`` ⟹ 自读。
        validator_module: `hardening`（测试可注入替身）。
        allow_disabled_validator: 见 `_gate2`（反证专用）。
        scenario: 场景名（写进 `extra`，便于报告定位）。
        extra: 附加信息（进 `Verdict.extra`）。

    Returns:
        `Verdict`（`passed` 为两门合成）。
    """
    actual = counts_from_ledger(ledger)
    g1 = _gate1(expected, actual)
    g2 = _gate2(validator_module, allow_disabled_validator)
    info: dict[str, Any] = {"actual_counts": actual}
    if scenario:
        info["scenario"] = scenario
    if extra:
        info.update(extra)
    return Verdict(gate1=g1, gate2=g2, extra=info)


def aggregate(verdicts: Iterable[Verdict]) -> Verdict:
    """多进程（worker）结果聚合（SR18-Q3）。

    ★判据：**任一进程违例 = 全局失败**（不是"多数通过"）。
    真源码里 TP/EP 各 rank 是**协作**关系，任一 rank 数据错 ⟹ 整个推理错。

    Args:
        verdicts: 各 worker 的 `Verdict`。

    Returns:
        合成的 `Verdict`（`extra["workers"]` = 各 worker 的 code）。
    """
    vs = list(verdicts)
    if not vs:
        empty = GateResult("①", False, "无 worker 结果（空聚合）")
        empty2 = GateResult("②", False, "无 worker 结果（空聚合）")
        return Verdict(gate1=empty, gate2=empty2)

    g1 = GateResult(
        "①",
        all(v.gate1.passed for v in vs),
        f"{sum(v.gate1.passed for v in vs)}/{len(vs)} worker 门①通过",
    )
    bad = [(i, v) for i, v in enumerate(vs) if not v.gate2.passed]
    if bad:
        # ★把**违例**的 worker 明细带上来（聚合后仍能定位）
        head = "; ".join(f"worker{i}: {v.gate2.detail}" for i, v in bad[:3])
        g2 = GateResult("②", False, f"{len(bad)}/{len(vs)} worker 违例 ⟹ 全局失败: {head}")
    else:
        g2 = GateResult("②", True, f"{len(vs)}/{len(vs)} worker 零违例")
    return Verdict(
        gate1=g1, gate2=g2,
        extra={"workers": [v.code for v in vs]},
    )


# ============================================================
# 落盘（多进程聚合的真用途：各 worker 写文件，主进程汇总）
# ============================================================

def write_verdict(v: Verdict, path: str | Path) -> None:
    """把判决写成 JSON（多进程场景下各 worker 各写一份）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v.to_dict(), ensure_ascii=False, indent=2),
                 encoding="utf-8")


def read_verdict(path: str | Path) -> Verdict:
    """读回 `write_verdict` 写的判决（供 `aggregate` 汇总）。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Verdict(
        gate1=GateResult("①", bool(d["gate1"]["passed"]), d["gate1"].get("detail", "")),
        gate2=GateResult("②", bool(d["gate2"]["passed"]), d["gate2"].get("detail", "")),
        extra=dict(d.get("extra", {})),
    )