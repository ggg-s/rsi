"""层 2：`vllm::*` 自定义算子补 CPU key 的「自动推断」契约测试（2026-10-12）。

## 为什么需要

`vllm_custom_ops` 包装 `direct_register_custom_op`，给 `vllm::*` op **补 CPU
dispatch key**（mock 张量落 CPU，缺键必 `NotImplementedError`）。补键时按类别分流：

- **算子型**（大计算）⟹ 绑**不真算**的实现（否则 131072-token prefill 在 CPU 上
  真做 43 层 GEMM，worker 跑十几分钟不完）。裁定实现优先级：
  ① 真源码**声明的 `fake_impl`**（同 shape、不真算）；② 缺失/不可用时退 `zeros` 兜底。
- **通信/形状型**（vllm-ascend 自己的 Python 逻辑）⟹ 绑 `op_func`（原样真跑）。

★根治升级（v0.30 / 任务 #269）：判据从「**硬编码 `_TENSOR_OPS` 名单**」改为
「**真源码声明了 `fake_impl`** 或 在白名单内」—— 面向未来（vllm 新增算子型 op
几乎都带 `fake_impl`，自动被覆盖）。本测试锁死：

1. **`fake_impl` 型自动绑假值**（★核心：不在 `_TENSOR_OPS` 名单也生效）。
2. **`_FAKE_UNUSABLE`**（`quantize` 的 fake 内部仍调真算子）⟹ 强制走 zeros 兜底。
3. **无 `fake_impl` 且不在名单**（通信/形状型）⟹ 绑 `op_func` 真跑。
4. **只补非 CPU 的键**（`dispatch_key=="CPU"` 调用方已指定 ⟹ 不重复补）。
5. **`_TENSOR_OPS` 名单仍在**（兜底层：无 `fake_impl` 的老算子型 op 仍需名单）。

★隔离：造**假 vllm 模块**（`vllm.utils.torch_utils`）在**子进程**里跑，
不污染真环境（本机无 vllm）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage9_layer2_vllm_custom_ops.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_MOCK = _REPO / "mock_packages"
if str(_MOCK) not in sys.path:
    sys.path.insert(0, str(_MOCK))

# 场景代码的公共前缀：造假 `vllm.utils.torch_utils` + 假 `vllm_lib`，
# 让 `vllm_custom_ops.install()` 能包装到一个可观测的注册器上。
_PRELUDE = r"""
import os, sys, types, json
sys.path.insert(0, {mock!r})
os.environ.pop('MOCK_AUTOLOAD', None)

# ---- 造假 vllm 包树：vllm / vllm.utils / vllm.utils.torch_utils ----
vllm = types.ModuleType('vllm')
vllm.__path__ = []
utils = types.ModuleType('vllm.utils')
utils.__path__ = []
tu = types.ModuleType('vllm.utils.torch_utils')

REGISTRY = []   # 记录每次 lib.impl(op_name, impl, dispatch_key)

class _FakeLib:
    def impl(self, name, fn, dispatch_key=None):
        REGISTRY.append({{'op': name, 'impl': getattr(fn, '__name__', str(fn)),
                         'key': dispatch_key}})

def direct_register_custom_op(op_name, op_func, *args, **kwargs):
    # 真源码签名含 dispatch_key/fake_impl/target_lib 等（关键字传入）
    return 'registered:' + op_name

tu.direct_register_custom_op = direct_register_custom_op
tu.vllm_lib = _FakeLib()
vllm.utils = utils
utils.torch_utils = tu
sys.modules['vllm'] = vllm
sys.modules['vllm.utils'] = utils
sys.modules['vllm.utils.torch_utils'] = tu

from mock_torch_npu import vllm_custom_ops as vco
vco.install()

# ★模拟**真消费方**：真源码写 `from vllm.utils.torch_utils import
#   direct_register_custom_op`（复制函数对象）⟹ `install()` 的
#   `_patch_imported_consumers` 会把 `tu.direct_register_custom_op` 回填为 patched。
#   ⟹ 场景代码必须经**回填后**的 `direct_register_custom_op` 调用，才能观测到补键。
#   这里重新绑定为 tu 上（已回填）的版本。
direct_register_custom_op = tu.direct_register_custom_op
assert getattr(direct_register_custom_op, '_mock_dual_key', False), (
    "回填失败：tu.direct_register_custom_op 未被包成 patched")
"""


def _run_scene(calls_src: str) -> dict:
    """跑一段「调用假 direct_register_custom_op」的场景，回传 REGISTRY。"""
    script = _PRELUDE.format(mock=str(_MOCK)) + "\n" + calls_src + "\n" + (
        "print('__RESULT__' + json.dumps("
        "{'REGISTRY': REGISTRY, 'patched': vco.patched_ops(),"
        " 'tensor_patched': vco.tensor_patched_ops()}))\n"
    )
    env = dict(os.environ)
    env.pop("MOCK_AUTOLOAD", None)
    env.pop("PYTHONPATH", None)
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


def _reg_by_op(reg: list, op: str) -> dict:
    """取某个 op 的 CPU 键注册记录。"""
    for r in reg:
        if r["op"] == op and r["key"] == "CPU":
            return r
    return {}


class TestFakeImplAutoInference:
    """★核心（v0.30 升级）：声明 `fake_impl` ⟹ 自动绑假值（无需进名单）。"""

    def test_fake_impl_op_binds_fake_not_opfunc(self):
        """真实新增算子型 op 带 `fake_impl` ⟹ CPU 键绑 fake（不真算）。"""
        calls = (
            "def my_brand_new_gemm(x, y):\n"
            "    return 'REAL_GEMM'\n"
            "def my_brand_new_gemm_fake(x, y):\n"
            "    return 'FAKE'\n"
            "direct_register_custom_op('my_brand_new_gemm', my_brand_new_gemm,\n"
            "    fake_impl=my_brand_new_gemm_fake, dispatch_key='PrivateUse1')\n"
        )
        r = _run_scene(calls)
        rec = _reg_by_op(r["REGISTRY"], "my_brand_new_gemm")
        assert rec, r["REGISTRY"]
        assert rec["impl"] == "my_brand_new_gemm_fake", (
            "声明了 fake_impl ⟹ CPU 键必须绑 fake（不真算）: " + str(rec))
        assert r["tensor_patched"].get("my_brand_new_gemm") is True, r

    def test_op_in_tensor_list_without_fake_uses_zeros(self):
        """名单内但**无** `fake_impl` ⟹ 退 zeros 兜底（非真算、非原 op_func）。"""
        calls = (
            "def unquantized_gemm(x, weight, bias=None):\n"
            "    return 'REAL'\n"
            "direct_register_custom_op('unquantized_gemm', unquantized_gemm,\n"
            "    dispatch_key='PrivateUse1')\n"
        )
        r = _run_scene(calls)
        rec = _reg_by_op(r["REGISTRY"], "unquantized_gemm")
        assert rec, r["REGISTRY"]
        # zeros 兜底的实现名以 mock_cpu_ 开头
        assert rec["impl"].startswith("mock_cpu_"), (
            "名单内无 fake_impl ⟹ 应退 zeros 兜底: " + str(rec))


class TestCommunicationOpsReallyRun:
    """通信/形状型（无 fake_impl、不在名单）⟹ 绑 op_func 真跑。"""

    def test_comm_op_binds_opfunc(self):
        calls = (
            "def maybe_pad_and_reduce(x):\n"
            "    return 'COMM_LOGIC'\n"
            "direct_register_custom_op('maybe_pad_and_reduce', maybe_pad_and_reduce,\n"
            "    dispatch_key='PrivateUse1')\n"
        )
        r = _run_scene(calls)
        rec = _reg_by_op(r["REGISTRY"], "maybe_pad_and_reduce")
        assert rec, r["REGISTRY"]
        assert rec["impl"] == "maybe_pad_and_reduce", (
            "通信/形状型必须原样真跑: " + str(rec))
        assert r["tensor_patched"].get("maybe_pad_and_reduce") is None, r


class TestFakeUnusable:
    """`_FAKE_UNUSABLE`（quantize 的 fake 内部仍调真算子）⟹ 强制 zeros 兜底。"""

    def test_quantize_with_fake_still_uses_zeros(self):
        calls = (
            "def quantize(x):\n"
            "    return 'REAL_QUANT'\n"
            "def quantize_fake(x):\n"
            "    return 'FAKE_BUT_USES_NPU'\n"
            "direct_register_custom_op('quantize', quantize,\n"
            "    fake_impl=quantize_fake, dispatch_key='PrivateUse1')\n"
        )
        r = _run_scene(calls)
        rec = _reg_by_op(r["REGISTRY"], "quantize")
        assert rec, r["REGISTRY"]
        assert rec["impl"].startswith("mock_cpu_"), (
            "quantize 在 _FAKE_UNUSABLE ⟹ 即便声明 fake_impl 也走 zeros: " + str(rec))


class TestDispatchKeyGuard:
    """只补非 CPU 的键（调用方显式 CPU ⟹ 不重复补）。"""

    def test_already_cpu_key_not_repatch(self):
        calls = (
            "def some_op(x):\n"
            "    return 'X'\n"
            "direct_register_custom_op('some_op', some_op, dispatch_key='CPU')\n"
        )
        r = _run_scene(calls)
        # dispatch_key 已是 CPU ⟹ 不补 ⟹ 无 CPU 注册记录
        assert _reg_by_op(r["REGISTRY"], "some_op") == {}, r["REGISTRY"]

    def test_privateuse1_key_gets_cpu_patch(self):
        calls = (
            "def another_comm(x):\n"
            "    return 'X'\n"
            "direct_register_custom_op('another_comm', another_comm,\n"
            "    dispatch_key='PrivateUse1')\n"
        )
        r = _run_scene(calls)
        rec = _reg_by_op(r["REGISTRY"], "another_comm")
        assert rec and rec["key"] == "CPU", r["REGISTRY"]


class TestTensorOpsListStillPresent:
    """兜底层：`_TENSOR_OPS` 名单仍在（无 fake_impl 的老算子型 op 靠它）。"""

    def test_tensor_ops_contains_known_gemm(self):
        from mock_torch_npu import vllm_custom_ops as vco

        assert "unquantized_gemm" in vco._TENSOR_OPS, vco._TENSOR_OPS
        assert "quantize" in vco._FAKE_UNUSABLE, vco._FAKE_UNUSABLE


class TestSpShapeFakePadAware:
    """★F18c（#428→#437）：SP(flash_comm_v1) TP-collective 形状型 op 特供 fake。

    根因（#428，已修正）：真源码 fake 的 pad 语义掉行/伪 OOB 的**修法**，经
    **#437 实证修正**：pad-aware（reduce `(N+pad)//tp` / gather `N*tp-pad`）是
    **形式④ fold 崩溃引入源**（50-48 §4.6/§4.7 受控对照）；正解 = **完全对齐真
    源码 fake**（`register_custom_ops.py:108-122`）：gather `N*tp`（无 `-pad`）、
    reduce `N//tp`（无 `+pad`）。非 flash 场景形状不变（零变化）。
    """

    def test_shared_core_function_reduce_flash_pad(self):
        """flash 时 reduce 对齐真源码 fake：N//tp（无 +pad）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        rows = vco._sp_shape_fake_rows("maybe_pad_and_reduce", 3, tp=2, pad=1, flash_comm_v1_enabled=True)
        assert rows == 1, f"3 tokens ÷ TP2 = 1 行/rank（对齐真 fake `x.shape[0]//tp`），实际 {rows}"

    def test_shared_core_function_gather_flash_unpad(self):
        """flash 时 gather 对齐真源码 fake：N*tp（无 -pad）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        rows = vco._sp_shape_fake_rows("maybe_all_gather_and_maybe_unpad", 2, tp=2, pad=1, flash_comm_v1_enabled=True)
        assert rows == 4, f"2 行/rank × TP2 = 4（对齐真 fake `x.shape[0]*tp`），实际 {rows}"

    def test_roundtrip_restores_original_n(self):
        """★★#437 核心不变量：round-trip 必须是**纯折半+放大**（无 pad 参与）。

        旧 pad-aware 版断言「精确恢复原 n」；受控对照证明该断言本身是形式④ 折叠
        源（gather `-pad` ⟹ 每层少 pad 行 ⟹ round-trip 不恢复 ⟹ 单调折半到 n/8
        ⟹ PP1 `copy_len` mismatch 崩 a(2048)vs(512)）。#437 后 round-trip =
        `(N//tp)*tp`（真源码 fake 语义）⟹ **pad 参数必须不参与**；若某版实现
        偷偷把 pad 引入 round-trip ⟹ 本测试 FAIL（回归门）。
        """
        from mock_torch_npu import vllm_custom_ops as vco

        for n, pad, tp in [(3, 1, 2), (6, 2, 2), (7, 1, 4), (5, 3, 4)]:
            mid = vco._sp_shape_fake_rows("maybe_pad_and_reduce", n, tp=tp, pad=pad, flash_comm_v1_enabled=True)
            back = vco._sp_shape_fake_rows(
                "maybe_all_gather_and_maybe_unpad", mid, tp=tp, pad=pad, flash_comm_v1_enabled=True
            )
            assert mid == n // tp, f"reduce n={n} tp={tp} 应折半 {n // tp}（不涉 pad），实际 {mid}"
            assert back == (n // tp) * tp, (
                f"SP round-trip n={n} tp={tp} 应回 {(n // tp) * tp}（纯折半+放大），实际 {back}")

    def test_pad_aware_regression_is_detected(self):
        """★★#437 反证：若未来回归 pad-aware 语义，现行断言必 FAIL。

        用**模拟 pad-aware 版公式**（reduce `(n+pad)//tp` / gather `mid*tp-pad`）
        跑同一组 round-trip 输入验证它有区分度：对整除场景 pad-aware 也能恢复，
        但对**不整除**场景（真源码 fake 本就 floor）它会产生与现行语义**不同**
        的行数（含 0 行的可能）—— 而本文件既有断言（`n//tp` / `(n//tp)*tp`）
        会把它当错 ⟹ 证明回归会被现有测试网兜住。此测试只为**钉住"区分度"**，
        不新增实现依赖。
        """
        # pad-aware 模拟（= F18c-on 已证伪的语义）
        def pad_aware_reduce(n: int, pad: int, tp: int) -> int:
            return (n + pad) // tp

        def pad_aware_gather(mid: int, pad: int, tp: int) -> int:
            return mid * tp - pad

        # 不整除场景：现行断言（`n//tp`）与 pad-aware（`(n+pad)//tp`）不同 ⟹ 有区分度
        n, pad, tp = 5, 1, 2
        cur = n // tp
        padv = pad_aware_reduce(n, pad, tp)
        assert cur != padv, "反证无效：该输入下两种语义竟同值（换输入）"
        # 现行约束下 gather 的 round-trip == (n//tp)*tp；pad-aware 版 ≠ ⟹ 本可 FAIL
        back_cur = (n // tp) * tp
        back_pad = pad_aware_gather(pad_aware_reduce(n, pad, tp), pad, tp)
        assert back_cur != back_pad, "反证无效：round-trip 两种语义同值（换输入）"

    def test_non_flash_shape_unchanged(self):
        """DSV4（关 enable_flashcomm1）⟹ 形状不变（零变化红线）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        assert vco._sp_shape_fake_rows("maybe_pad_and_reduce", 5, tp=2, pad=1, flash_comm_v1_enabled=False) == 5
        assert vco._sp_shape_fake_rows("maybe_all_gather_and_maybe_unpad", 5, tp=2, pad=1, flash_comm_v1_enabled=False) == 5

    def test_gather_requires_label(self):
        """gather 只在 label=True 时聚合（对齐真 impl `:47 flash and label`）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        assert vco._sp_shape_fake_rows(
            "maybe_all_gather_and_maybe_unpad", 2, tp=2, pad=1, flash_comm_v1_enabled=True, label=False
        ) == 2

    def test_ep_bypass_reduce_keeps_old_floor(self):
        """ep_bypass（无 pad 逻辑）⟹ 保持旧 `//tp` 语义。"""
        from mock_torch_npu import vllm_custom_ops as vco

        rows = vco._sp_shape_fake_rows(
            "maybe_pad_and_reduce", 3, tp=2, pad=1, flash_comm_v1_enabled=False, ep_bypass=True
        )
        assert rows == 1

    def test_cpu_impl_for_returns_pad_aware_fake(self):
        """`_cpu_impl_for` 对 SP 形状型 op 特供 `mock_cpu_sp_*`（优先于真源码 fake）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        real_fake = lambda x: "REAL_FAKE"  # noqa: E731 - 真源码 fake 占位
        impl = vco._cpu_impl_for("maybe_pad_and_reduce", lambda x: "X", {"fake_impl": real_fake})
        assert impl.__name__ == "mock_cpu_sp_maybe_pad_and_reduce", impl.__name__
        assert impl is not real_fake, "必须特供 pad-aware fake，不绑真源码带缺陷的 fake"
        impl2 = vco._cpu_impl_for("maybe_all_gather_and_maybe_unpad", lambda x: "X", {"fake_impl": real_fake})
        assert impl2.__name__ == "mock_cpu_sp_maybe_all_gather_and_maybe_unpad", impl2.__name__

    def test_non_sp_op_unaffected(self):
        """非 SP 形状型 op 不走特供（f18b 分流保持原样）。"""
        from mock_torch_npu import vllm_custom_ops as vco

        assert "unquantized_gemm" not in vco._SP_SHAPE_OPS
        fake = lambda x: "FAKE"  # noqa: E731
        impl = vco._cpu_impl_for("unquantized_gemm", lambda x: "X", {"fake_impl": fake})
        assert impl == fake, "非 SP op 仍按 F18b 绑真源码 fake"


class TestSpShapeFakeImplBehavior:
    """行为级：`_make_sp_shape_fake` 产物在假 `_EXTRA_CTX` 下产出正确的 pad-aware shape。

    隔离：子进程注入假 `vllm_ascend.ascend_forward_context` / `vllm_ascend.utils` 树，
    测 dynamic import 与回退安全（本机无 vllm ⟹ 不走真模块）。
    """

    _CTX_PRELUDE = r"""
import os, sys, types, json, torch
sys.path.insert(0, {mock!r})
os.environ.pop('MOCK_AUTOLOAD', None)
va = types.ModuleType('vllm_ascend'); va.__path__ = []
afc = types.ModuleType('vllm_ascend.ascend_forward_context')
ctx = types.SimpleNamespace(flash_comm_v1_enabled={flash!r}, pad_size={pad!r})
afc._EXTRA_CTX = ctx
u = types.ModuleType('vllm_ascend.utils')
u.enable_sp_by_pass = lambda: {ep!r}
va.ascend_forward_context = afc; va.utils = u
sys.modules['vllm_ascend'] = va
sys.modules['vllm_ascend.ascend_forward_context'] = afc
sys.modules['vllm_ascend.utils'] = u
vl = types.ModuleType('vllm'); vl.__path__ = []
vd = types.ModuleType('vllm.distributed')
vd.get_tensor_model_parallel_world_size = lambda: {tp!r}
vl.distributed = vd
sys.modules['vllm'] = vl
sys.modules['vllm.distributed'] = vd
from mock_torch_npu import vllm_custom_ops as vco
"""

    def _run_behavior(self, flash: bool, pad: int, tp: int, ep: bool) -> dict:
        script = self._CTX_PRELUDE.format(
            mock=str(_MOCK), flash=flash, pad=pad, tp=tp, ep=ep
        ) + (
            "x = torch.empty(3, 6144)\n"
            "red = vco._make_sp_shape_fake('maybe_pad_and_reduce')(x).shape[0]\n"
            "xg = torch.empty(red if red else 1, 6144)\n"
            "gath = vco._make_sp_shape_fake('maybe_all_gather_and_maybe_unpad')(xg, True).shape[0]\n"
            "bad = vco._make_sp_shape_fake('maybe_all_gather_and_maybe_unpad')(xg, False).shape[0]\n"
            "print('__RESULT__' + json.dumps({'red': red, 'gath': gath, 'bad': bad}))\n"
        )
        env = dict(os.environ)
        env.pop("MOCK_AUTOLOAD", None)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=str(_REPO))
        for ln in proc.stdout.splitlines():
            if ln.startswith("__RESULT__"):
                return json.loads(ln[len("__RESULT__"):])
        raise AssertionError(f"子进程未产出结果。rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}")

    def test_flash_roundtrip_shape(self):
        """flash:pad=1,tp=2 ⟹ reduce(3)=1、gather(1)=2、label=False 不变（#437 对齐真 fake）。"""
        r = self._run_behavior(flash=True, pad=1, tp=2, ep=False)
        assert r == {"red": 1, "gath": 2, "bad": 1}, r

    def test_non_flash_shape_unchanged_behavior(self):
        """非 flash ⟹ reduce/gather 均形状不变（DSV4 零变化）。"""
        r = self._run_behavior(flash=False, pad=0, tp=2, ep=False)
        assert r["red"] == 3 and r["gath"] == 3, r
