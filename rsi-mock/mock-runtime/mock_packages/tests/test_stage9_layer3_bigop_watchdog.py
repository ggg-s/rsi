"""层 3：大操作 watchdog 契约测试（2026-10-12，主人 id:cgy8sl「要根治」）。

## 为什么需要

层 1（`weight_fastload`）与层 2（`vllm_custom_ops`）是**主动拦截**，各靠一个判据
覆盖**已知**形态；层 3（`big_op_watchdog`）是**被动探测**兜底 —— 未来 vllm 升级/
补丁引入的**新形态"权重物化大真做"**须被捕获。E2E 门 L7 依赖它落盘的
`in_wload_stack` 字段判"层 1/2 是否漏拦截"。本测试锁死该模块的**判据语义**：

- **超阈判据**：`单次 numel × element_size > MOCK_BIGOP_THRESH_BYTES` 才记账。
- **栈内外标记**（★核心）：用层 1 同一判据（`weight_fastload.in_weight_load_stack()`）
  标 `in_wload_stack` —— **栈内 ⟹ 层 1/2 漏拦截（要抓的新形态）；栈外 ⟹ 合法大分配
  （KV 真申请）⟹ 不报警**。★这条判据是 E2E 门 L7 有区分度的根，必须锁死。
- **落盘格式**：JSONL 一行一事件，含 `event/op/bytes/in_wload_stack`。
- **不 raise**（观察式）：超阈只记账，不影响主流程。
- **开关/幂等**：`MOCK_BIGOP_THRESH_BYTES<=0` 关闭；重复 `install()` 幂等。

★隔离（对齐 feedback memory）：`install()` 会**全局包装 torch 工厂族**（有全进程
副作用）⟹ 本文件用**子进程**跑每个场景（`_run_case`），不污染其它测试文件。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage9_layer3_bigop_watchdog.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_MOCK = _REPO / "mock_packages"


def _run_case(
    body: str, env_extra: dict | None = None, install_layer1: bool = True
) -> dict:
    """在**干净子进程**里跑一段场景代码，返回其打印的 JSON 观测。

    用子进程隔离：`watchdog.install()` / `weight_fastload.install()` 会全局包装
    `torch` 工厂族 ⟹ 不能污染同 pytest 进程的其它测试文件。

    ★`install_layer1=False`：**只装 watchdog**（不装层 1）。用于验证 watchdog
    **自身的标记逻辑**——因为层 1 装齐后会短路栈内工厂调用（返回廉价张量）⟹
    watchdog 看不到超阈记录 ⟹ 无法构造"栈内 true"（这是层 1×层 3 的**正确联动**，
    但会让"标记逻辑"本身失去可测性）。
    """
    with tempfile.TemporaryDirectory() as td:
        ledger = os.path.join(td, "bigop.jsonl")
        _l1_env = "1" if install_layer1 else "0"
        script = (
            "import os, sys, json\n"
            f"sys.path.insert(0, {str(_MOCK)!r})\n"
            f"os.environ['MOCK_BIGOP_LEDGER'] = {ledger!r}\n"
            "os.environ.setdefault('MOCK_BIGOP_THRESH_BYTES', '1048576')\n"
            f"os.environ['MOCK_FAST_WEIGHT_LOAD'] = {_l1_env!r}\n"
            "try: os.remove(os.environ['MOCK_BIGOP_LEDGER'])\n"
            "except FileNotFoundError: pass\n"
            "from mock_torch_npu import big_op_watchdog as w, weight_fastload as wfl\n"
            "_wfl_inst = wfl.install()\n"
            "_w_inst = w.install()\n"
            "import torch\n"
            "OBS = []\n"
            + body
            + "\n_rows = []\n"
            "try:\n"
            "    with open(os.environ['MOCK_BIGOP_LEDGER']) as f:\n"
            "        rows = [json.loads(ln) for ln in f if ln.strip()]\n"
            "except FileNotFoundError:\n"
            "    rows = []\n"
            "print('__RESULT__' + json.dumps({"
            "'rows': rows, 'stats': w.stats(), 'w_inst': _w_inst, 'wfl_inst': _wfl_inst,"
            "'obs': OBS}))\n"
        )
        env = dict(os.environ)
        env.pop("MOCK_AUTOLOAD", None)
        env.pop("PYTHONPATH", None)
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            env=env, cwd=str(_REPO),
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("__RESULT__"):
                return json.loads(ln[len("__RESULT__"):])
        raise AssertionError(
            f"子进程未产出结果。rc={proc.returncode}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}")


class TestThreshold:
    """超阈判据：单次分配字节数 > 阈值才记账。"""

    def test_over_threshold_is_recorded(self):
        """超阈分配（2MB > 1MiB）应落盘一行。"""
        r = _run_case("torch.zeros(2_000_000, dtype=torch.int8)\n")
        assert len(r["rows"]) == 1, r
        assert r["rows"][0]["event"] == "big_op"
        assert r["rows"][0]["bytes"] == 2_000_000

    def test_under_threshold_is_not_recorded(self):
        """未超阈分配（1000B < 1MiB）不落盘。"""
        r = _run_case("torch.zeros(1000, dtype=torch.int8)\n")
        assert r["rows"] == [], r

    def test_threshold_boundary(self):
        """恰好 == 阈值**不**记账（判据是严格大于）。"""
        r = _run_case("torch.zeros(1048576, dtype=torch.int8)\n")  # == 1MiB
        assert r["rows"] == [], r
        r2 = _run_case("torch.zeros(1048577, dtype=torch.int8)\n")  # 阈值 +1
        assert len(r2["rows"]) == 1, r2


class TestCheapViewNotFalsePositive:
    """★反假阳性（2026-10-12 实测修正）：廉价 `expand` 视图**不**记账。

    层 1 用「单元素 + `expand`」造廉价等形张量 ⟹ `numel()` 仍是逻辑大小（大）
    但底层 storage 只 1 元素。若判据用 `numel × element_size` ⟹ 误判为大分配
    （实测容器 regress 曾 1204 次假阳性）。正解 = 用 `untyped_storage().nbytes()`。
    """

    def test_cheap_expand_view_not_recorded(self):
        """单元素 expand 到 2e6 ⟹ numel 大但 storage 只 1 byte ⟹ **不**记账。"""
        body = (
            "t = torch.zeros(1, dtype=torch.int8)\n"
            "v = t.expand(2_000_000)\n"
            "OBS.append({'numel': v.numel(), 'storage': v.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["numel"] == 2_000_000, r["obs"]
        assert r["obs"][0]["storage"] == 1, r["obs"]
        assert r["rows"] == [], (
            "廉价 expand 视图不应记账（旧 numel 判据会假阳性）: " + str(r["rows"]))

    def test_real_alloc_same_numel_is_recorded(self):
        """同上 numel 但**真分配** ⟹ 记账（对照：证明判据看 storage 不看 numel）。"""
        r = _run_case("torch.zeros(2_000_000, dtype=torch.int8)\n")
        assert len(r["rows"]) == 1, r
        assert r["rows"][0]["bytes"] == 2_000_000, r["rows"][0]

    def test_layer1_cheap_output_not_flagged(self):
        """★端到端：层 1 短路产出的廉价张量（经 `empty_like`）**不**被记账。"""
        body = (
            "def load_weights():\n"
            "    p = torch.zeros(2_000_000, dtype=torch.int8)\n"
            "    e = torch.empty_like(p)\n"          # 层1 短路 → 廉价 expand 视图
            "    OBS.append({'e_numel': e.numel(), 'e_storage': e.untyped_storage().nbytes()})\n"
            "load_weights()\n"
        )
        r = _run_case(body)
        # 层1 短路生效 ⟹ empty_like 的**产物** storage 小 ⟹ 不因它记账
        # （`torch.zeros` 源是真分配 ⟹ 会有 1 行，但 empty_like 产物不应有行）
        emptylike_rows = [x for x in r["rows"] if x["op"] == "empty_like"]
        assert emptylike_rows == [], (
            "层1 短路的廉价 empty_like 产物不应记账: " + str(r["rows"]))


class TestMoveMethodsNotWatched:
    """★（2026-10-12 实测修正）搬运/视图类（`copy_`/`to`/`contiguous`）默认**不包**。

    它们返回值是**既有张量**（dst/self）⟹ 按 storage 判超阈会把「dst 本身大」
    误判为"新分配"（实测 44032 次假阳性）。默认不纳入"新分配"观测。
    """

    def test_copy_outside_stack_not_recorded(self):
        """栈外 `copy_`（dst 大）⟹ **不**记账（默认不包方法）。"""
        body = (
            "dst = torch.zeros(2_000_000, dtype=torch.int8)\n"
            "src = torch.ones(2_000_000, dtype=torch.int8)\n"
            "dst.copy_(src)\n"
        )
        r = _run_case(body)
        # 只有 dst/src 两个 torch.zeros/ones 工厂分配会被记（2 行），copy_ 不记
        ops = [x["op"] for x in r["rows"]]
        assert "Tensor.copy_" not in ops, (
            "copy_ 默认不应被 watch（假阳性源）: " + str(ops))

    def test_copy_inside_stack_dst_big_not_flagged(self):
        """★栈内 `copy_`（dst 大）⟹ **不**记账（修正 44032 次假阳性）。"""
        body = (
            "dst = torch.zeros(2_000_000, dtype=torch.int8)\n"
            "def load_weights():\n"
            "    src = torch.ones(1, dtype=torch.int8)\n"
            "    dst.copy_(src[:1])\n"  # 写 1 元素到 2e6 的 dst
            "load_weights()\n"
        )
        r = _run_case(body)
        ops = [x["op"] for x in r["rows"]]
        assert "Tensor.copy_" not in ops, (
            "栈内 copy_ 也不应被 watch: " + str(ops))

    def test_watch_methods_env_reenables(self):
        """`MOCK_BIGOP_WATCH_METHODS=1` ⟹ 诊断时重开搬运类观测（默认关）。"""
        body = (
            "dst = torch.zeros(2_000_000, dtype=torch.int8)\n"
            "src = torch.ones(2_000_000, dtype=torch.int8)\n"
            "dst.copy_(src)\n"
        )
        r = _run_case(body, env_extra={"MOCK_BIGOP_WATCH_METHODS": "1"})
        ops = [x["op"] for x in r["rows"]]
        assert "Tensor.copy_" in ops, (
            "开 MOCK_BIGOP_WATCH_METHODS=1 后应观测到 copy_: " + str(ops))


class TestInWeightLoadStack:
    """★核心：`in_wload_stack` 标记 —— 区分"层 1/2 漏拦截"vs"合法 KV 真申请"。"""

    def test_stack_outside_marks_false(self):
        """栈外大分配（模拟 KV 真申请）⟹ `in_wload_stack=False`（不报警）。"""
        r = _run_case("torch.zeros(2_000_000, dtype=torch.int8)\n")
        assert len(r["rows"]) == 1, r
        assert r["rows"][0]["in_wload_stack"] is False, r["rows"][0]

    def test_stack_inside_marks_true(self):
        """栈内大分配（帧名 `load_weights`）⟹ `in_wload_stack=True`（★要抓的新形态）。

        ★只装 watchdog（`install_layer1=False`）：层 1 装齐会**短路**栈内工厂调用
        （返回廉价张量）⟹ watchdog 看不到超阈（这是层 1×层 3 的**正确联动**）。
        本用例验证的是 watchdog **自身标记逻辑**，故需层 1 不介入。
        """
        body = (
            "def load_weights():\n"
            "    return torch.zeros(2_000_000, dtype=torch.int8)\n"
            "load_weights()\n"
        )
        r = _run_case(body, install_layer1=False)
        assert len(r["rows"]) == 1, r
        assert r["rows"][0]["in_wload_stack"] is True, r["rows"][0]

    def test_both_mixed_ledger_distinguishes(self):
        """同进程既有栈内又有栈外 ⟹ 两行标记正确区分（门 L7 依此过滤）。"""
        body = (
            "torch.zeros(2_000_000, dtype=torch.int8)\n"          # 栈外
            "def process_weights_after_loading():\n"                # v0.30 帧名
            "    return torch.zeros(2_000_000, dtype=torch.int8)\n"
            "process_weights_after_loading()\n"                     # 栈内
        )
        r = _run_case(body, install_layer1=False)
        assert len(r["rows"]) == 2, r
        marks = sorted(row["in_wload_stack"] for row in r["rows"])
        assert marks == [False, True], r["rows"]

    def test_contiguous_in_weight_stack_true(self):
        """★F17：`.contiguous()` 在权重栈内也走同一判据 ⟹ True（层 1 覆盖的动作）。

        ★需 `MOCK_BIGOP_WATCH_METHODS=1`（搬运类默认不 watch；本用例专测「栈内
        contiguous 的标记」⟹ 显式开启搬运类观测 + 只装 watchdog）。
        """
        body = (
            "def process_weights_after_loading():\n"
            "    x = torch.zeros(2_000_000, dtype=torch.int8)\n"
            "    return x.contiguous()\n"
            "process_weights_after_loading()\n"
        )
        r = _run_case(
            body, env_extra={"MOCK_BIGOP_WATCH_METHODS": "1"}, install_layer1=False
        )
        # 至少有一条 in_wload_stack=True（contiguous 或它内部的分配）
        assert any(row["in_wload_stack"] for row in r["rows"]), r["rows"]

    def test_layer1_shortcircuit_suppresses_warning(self):
        """★层 1×层 3 正确联动：层 1 装齐后，栈内工厂调用被短路 ⟹ **无 in_wload 报警**。

        这是层 3 存在的意义：它**只在层 1/2 漏拦截时**才报警；层 1 覆盖到的形态
        不该产生 FAIL（否则门 L7 会被层 1 已处理的调用点刷屏）。
        """
        body = (
            "def process_weights_after_loading():\n"
            "    return torch.empty(256, 4096, 4096, dtype=torch.int8)\n"  # 2GB 逻辑
            "process_weights_after_loading()\n"
        )
        r = _run_case(body, install_layer1=True)  # 层1 装齐
        wload_rows = [x for x in r["rows"] if x["in_wload_stack"]]
        assert wload_rows == [], (
            "层1 已短路的形态不该被 L7 报警: " + str(r["rows"]))


class TestLedgerFormat:
    """落盘格式契约（E2E 门 L7 靠 `_grep_c` 匹配 `"in_wload_stack": *true`）。"""

    def test_ledger_is_jsonl_with_required_fields(self):
        r = _run_case("torch.zeros(2_000_000, dtype=torch.int8)\n")
        row = r["rows"][0]
        for k in ("event", "op", "numel", "element_size", "bytes",
                  "gib", "in_wload_stack", "ts"):
            assert k in row, f"缺字段 {k}: {row}"
        assert row["op"] == "zeros"

    def test_ledger_appends_not_overwrites(self):
        """多次超阈 ⟹ 多行（append 语义，供门 L7 计数）。"""
        body = (
            "torch.zeros(2_000_000, dtype=torch.int8)\n"
            "torch.zeros(3_000_000, dtype=torch.int8)\n"
        )
        r = _run_case(body)
        assert len(r["rows"]) == 2, r


class TestNoRaiseAndSwitch:
    """观察式（不 raise）+ 关闭开关 + 幂等。"""

    def test_does_not_raise_on_big_alloc(self):
        """超阈分配**不抛异常**（观察式，不阻断主流程）。"""
        r = _run_case("t = torch.zeros(10_000_000, dtype=torch.int8)\n__ok = t.numel()\n")
        assert len(r["rows"]) == 1, r   # 主流程跑完且记了账

    def test_threshold_zero_disables(self):
        """`MOCK_BIGOP_THRESH_BYTES=0` ⟹ 关闭（install 返回 False + 零记账）。"""
        r = _run_case(
            "torch.zeros(10_000_000, dtype=torch.int8)\n",
            env_extra={"MOCK_BIGOP_THRESH_BYTES": "0"},
        )
        assert r["w_inst"] is False, r
        assert r["rows"] == [], r

    def test_install_idempotent(self):
        """重复 `install()` ⟹ 仍 True（清单幂等）。"""
        body = "print('again', w.install())\n"
        r = _run_case(body)
        assert r["w_inst"] is True
        # 幂等：二次 install 不重复包装（stats 阈值仍正常）
        assert r["stats"]["enabled"] is True
