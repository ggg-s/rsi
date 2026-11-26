"""层 1：权重「零拷贝」短路判据契约测试（2026-10-12，主人 id:cgy8sl「要根治」）。

## 为什么需要

`MOCK_FAST_WEIGHT_LOAD=1` 时 `weight_fastload` 包装 `copy_`/`contiguous`/
`empty_like`，**只在权重加载调用栈内**短路（对齐主人 2026-09-20 裁定：
「模型权重不需要真的申请」）。本测试锁死三条**判据不变量**：

1. **栈内短路**：权重加载栈内 `copy_` 返回 `self`（不真搬，dst 内容不变）；
   `contiguous`/`empty_like` 返回**廉价等形**张量（shape/dtype 契约保留）。
2. **★栈外透明（硬约束）**：权重加载栈**外**的 `copy_` 必须走**原实现真搬** ——
   否则会破坏主人裁定的「KV cache 真申请 + 真搬」（F2 决议）。
3. **判据帧名覆盖 v0.30**：`in_weight_load_stack()` 应识别 v0.30 新增的
   `device_loading_context`（`vllm/model_executor/model_loader/utils.py` 的
   `__exit__` 对参数做 `empty_like(...).copy_` ⟹ mock 下真分配翻倍 ⟹ OOM）。

★隔离：`install()` 全局包装 `torch.Tensor.copy_` ⟹ 用**子进程**跑场景，不污染
同进程其它测试（对齐 feedback memory「顺序无关性」）。观测经 `OBS` 队列回传。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage9_layer1_weight_fastload.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_MOCK = _REPO / "mock_packages"


def _run_case(body: str, enabled: bool = True) -> dict:
    """在干净子进程里跑层 1 场景，返回 `{stats, inst, in_wload, obs}`。

    `obs` = 场景代码往 `OBS` 里 `append` 的内容（回传栈内观测值）。
    """
    script = (
        "import os, sys, json\n"
        f"sys.path.insert(0, {str(_MOCK)!r})\n"
        "os.environ.pop('MOCK_AUTOLOAD', None)\n"
        f"os.environ['MOCK_FAST_WEIGHT_LOAD'] = {('1' if enabled else '0')!r}\n"
        "from mock_torch_npu import weight_fastload as wfl\n"
        "_inst = wfl.install()\n"
        "import torch\n"
        "OBS = []\n"
        + body
        + "\nprint('__RESULT__' + json.dumps({"
        "'stats': wfl.stats(), 'inst': _inst,"
        "'in_wload': wfl.in_weight_load_stack(), 'obs': OBS}))\n"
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


class TestStackInsideShortCircuit:
    """权重加载栈内：短路（不真搬）。"""

    def test_copy_in_wload_stack_returns_self_and_no_copy(self):
        """栈内 `copy_` ⟹ 返回 self 且**dst 内容不变**（证明"不真搬"）。"""
        body = (
            "dst = torch.zeros(4, dtype=torch.float32)\n"
            "src = torch.ones(4, dtype=torch.float32)\n"
            "def load_weights():\n"
            "    return dst.copy_(src)\n"
            "ret = load_weights()\n"
            "OBS.append({'is_self': ret is dst, 'dst': dst.tolist()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["is_self"] is True, r["obs"]
        assert r["obs"][0]["dst"] == [0.0, 0.0, 0.0, 0.0], (
            "栈内 copy_ 短路后 dst 应保持原值（未真搬）: " + str(r["obs"]))
        assert r["stats"]["by_kind"].get("copy_", 0) >= 1, r

    def test_contiguous_in_wload_stack_shape_preserved(self):
        """栈内 `.contiguous()` ⟹ 廉价等形（shape 与源相同）。"""
        body = (
            "def process_weights_after_loading():\n"
            "    x = torch.arange(32, dtype=torch.int8).reshape(8, 4)\n"
            "    return x.contiguous()\n"
            "c = process_weights_after_loading()\n"
            "OBS.append({'shape': list(c.shape), 'dtype': str(c.dtype)})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [8, 4], r["obs"]
        assert "int8" in r["obs"][0]["dtype"], r["obs"]
        assert r["stats"]["by_kind"].get("contiguous", 0) >= 1, r

    def test_empty_like_in_wload_stack_v030_frame(self):
        """★v0.30：帧名 `device_loading_context` 内 `empty_like` ⟹ 廉价等形（消 OOM）。"""
        body = (
            "def device_loading_context():\n"
            "    p = torch.zeros(16, 8, dtype=torch.float32)\n"
            "    e = torch.empty_like(p)\n"
            "    return e\n"
            "e = device_loading_context()\n"
            "OBS.append({'shape': list(e.shape), 'dtype': str(e.dtype)})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [16, 8], r["obs"]
        assert "float32" in r["obs"][0]["dtype"], r["obs"]
        assert r["stats"]["by_kind"].get("empty_like", 0) >= 1, r


class TestFactoryPatch:
    """★（2026-10-12 实测补充）工厂族 `torch.empty/zeros/ones/full` 在栈内短路。

    层 3 watchdog 抓出：v0.30 的 `w8a8/w8a8_dynamic.py:163 get_weight` 用
    **`torch.empty`**（非 `empty_like`）造 MoE 专家权重（172 次 × 2 GiB）⟹ 层 1
    必须覆盖工厂族，否则真分配 344 GiB。
    """

    def test_empty_in_stack_cheap_shape_preserved(self):
        """栈内 `torch.empty(256,4096,4096)` ⟹ 廉价且 **shape 全保留**。

        ★2026-10-15：廉价底层由"单元素"改为"**末维长度**"（`_cheap_ones`）——
        GLM w4a8 `pack_to_int32` 的 ``weight.view(torch.int32)`` 要求末维 stride==1，
        故多维权重造末维长度（此处 storage=4096）；仍远小于逻辑大小（4 GiB）。
        """
        body = (
            "def process_weights_after_loading():\n"
            "    return torch.empty(256, 4096, 4096, dtype=torch.int8)\n"
            "t = process_weights_after_loading()\n"
            "OBS.append({'shape': list(t.shape), 'dtype': str(t.dtype),\n"
            "            'storage': t.untyped_storage().nbytes(),\n"
            "            'last_stride': t.stride(-1)})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [256, 4096, 4096], r["obs"]
        assert "int8" in r["obs"][0]["dtype"], r["obs"]
        # 末维 stride=1（支持 view(dtype)）；底层仅末维长度（KB 级），远小于 4 GiB
        assert r["obs"][0]["last_stride"] == 1, r["obs"]
        assert r["obs"][0]["storage"] == 4096, r["obs"]
        assert r["obs"][0]["storage"] < 256 * 4096 * 4096, r["obs"]
        assert r["stats"]["by_kind"].get("empty", 0) == 1, r["stats"]

    def test_empty_single_int_arg_big(self):
        """`torch.empty(N)`（单 int，超阈）⟹ 一维廉价。"""
        body = (
            "def load_weights():\n"
            "    return torch.empty(100_000_000, dtype=torch.float32)\n"  # 400MB > 64MB
            "t = load_weights()\n"
            "OBS.append({'shape': list(t.shape), 'storage': t.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [100_000_000], r["obs"]
        assert r["obs"][0]["storage"] <= 8, r["obs"]

    def test_full_in_stack_ignores_fill_big(self):
        """`torch.full((H,W), 3.0)` 超阈 ⟹ 廉价等形（fill 值无语义）。"""
        body = (
            "def load_weights():\n"
            "    return torch.full((4096, 4096), 3.0, dtype=torch.int8)\n"  # 16MB... 需 > 64MB
            "t = load_weights()\n"
            "OBS.append({'shape': list(t.shape), 'storage': t.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [4096, 4096], r["obs"]
        # 16MB < 64MB 阈值 ⟹ **不短路**（保留可写性）⟹ 真分配
        assert r["obs"][0]["storage"] == 4096 * 4096, r["obs"]

    def test_small_factory_not_shortcircuited_writable(self):
        """★（2026-10-12 血案修正）小张量**不**短路 ⟹ 保留可写性（slice 赋值可用）。

        `expert_map_manager.py:77` 的 `torch.full((256,), -1)` 随后被 `expert_map[a:b]=...`
        写入；若短路成 expand 视图 ⟹ 写入即抛 RuntimeError（引擎起不来）。
        """
        body = (
            "def load_weights():\n"
            "    return torch.full((256,), -1, dtype=torch.int32)\n"  # 1KB，远小于阈值
            "t = load_weights()\n"
            "t[10:20] = 5\n"   # slice 写入必须成功（真分配才可写）
            "OBS.append({'storage': t.untyped_storage().nbytes(), 'ok': True})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["storage"] == 256 * 4, r["obs"]  # 真分配（int32 × 256）
        assert r["obs"][0]["ok"] is True, r["obs"]

    def test_big_factory_shortcircuited(self):
        """超大张量（MoE 专家权重级）⟹ 短路（这正是要消除的 344GiB 分配）。

        ★2026-10-15：底层 = 末维长度（4096B），非 4 GiB ⟹ 生成分配被消除。
        """
        body = (
            "def process_weights_after_loading():\n"
            "    return torch.empty(256, 4096, 4096, dtype=torch.int8)\n"  # 4GB
            "t = process_weights_after_loading()\n"
            "OBS.append({'shape': list(t.shape), 'storage': t.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["shape"] == [256, 4096, 4096], r["obs"]
        assert r["obs"][0]["storage"] == 4096, r["obs"]  # 末维长度，远小于 4 GiB
        assert r["obs"][0]["storage"] < 256 * 4096 * 4096, r["obs"]

    def test_empty_outside_stack_really_allocates(self):
        """★硬约束：栈外 `torch.empty` **真分配**（KV/激活不受影响）。"""
        body = (
            "t = torch.empty(2000000, dtype=torch.int8)\n"
            "OBS.append({'storage': t.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["storage"] == 2_000_000, r["obs"]
        assert r["stats"]["calls"] == 0, r


class TestW4a8PackCompat:
    """★（2026-10-15）廉价视图必须兼容 w4a8 `pack_to_int32` 的 ``view(dtype)``。

    ## 为什么（GLM 启动阻塞根因）

    GLM-5.2 走 **w4a8c8** 量化（DSV4 走 w8a8）。`process_weights_after_loading_modelslim`
    （``w4a8.py:727``）末尾对权重执行：

        layer.w13_weight.data = self.pack_to_int32(layer.w13_weight.data)   # :777
        def pack_to_int32(self, weight):                                    # :638
            return weight.view(torch.int32).contiguous()                    # :644

    ``weight.view(torch.int32)`` 要求 **末维 stride==1**（torch 做不同元素尺寸 view
    的硬前提）。而层 1 短路 ``contiguous``/``empty_like``/工厂造的是 ``_cheap_like``
    产物——**旧实现 ``torch.zeros(1).expand(shape)`` 全维 stride=0** ⟹ GLM 引擎启动
    即抛 ``RuntimeError: self.stride(-1) must be 1 to view Char as Int ... but got 0``。

    ## 本测试锁死的不变量

    - **多维权重**：廉价视图 **末维 stride==1** ⟹ 可过 ``view(dtype)``；同时底层仍
      仅末维长度（≪ 总大小 ⟹ 未破坏"零拷贝"）。
    - **一维张量**：保持单元素（不变量：一维绝不走 ``view(dtype)`` 链 ⟹ 无需连续）。
    """

    def test_multidim_cheap_view_supports_view_dtype(self):
        """多维权重廉价视图（经 `contiguous` 短路）⟹ ``view(torch.int32)`` 成功。"""
        body = (
            "def load_weights():\n"
            "    w = torch.empty(256, 128, 4096, dtype=torch.int8)\n"  # 离线权重量化布局
            "    return w.transpose(1, 2).contiguous()\n"  # :728 真源码形态（contiguous 被短路）
            "t = load_weights()\n"
            "v = t.view(torch.int32)\n"  # pack_to_int32:644 真源码形态
            "OBS.append({'shape': list(t.shape), 'view_shape': list(v.shape),\n"
            "            'last_stride': t.stride(-1),\n"
            "            'storage': t.untyped_storage().nbytes()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["last_stride"] == 1, r["obs"]
        assert r["obs"][0]["view_shape"][-1] == 128 // 4, r["obs"]  # 末维 128 int8 → 32 int32
        assert r["obs"][0]["storage"] == 128, r["obs"]  # 末维长度（廉价），非 256*4096*128

    def test_multidim_factory_view_dtype(self):
        """工厂造的多维权重（`get_weight_modelslim` 形态）⟹ 末维 stride==1。"""
        body = (
            "def get_weight(num_experts, w13_output_size, hidden_sizes):\n"
            "    return torch.empty(num_experts, w13_output_size, hidden_sizes, dtype=torch.int8)\n"
            "t = get_weight(256, 128, 4096)\n"
            "v = t.view(torch.int32)\n"  # w4a8:644
            "OBS.append({'last_stride': t.stride(-1), 'view_ok': list(v.shape)[-1]})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["last_stride"] == 1, r["obs"]
        assert r["obs"][0]["view_ok"] == 4096 // 4, r["obs"]

    def test_one_dim_cheap_view_is_single_element(self):
        """一维超阈张量 ⟹ 单元素（stride=0），保持廉价（一维不走 view 链）。"""
        body = (
            "def load_weights():\n"
            "    return torch.empty(100_000_000, dtype=torch.int8)\n"  # 一维 100MB
            "t = load_weights()\n"
            "OBS.append({'storage': t.untyped_storage().nbytes(), 'last_stride': t.stride(-1)})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["storage"] == 1, r["obs"]
        assert r["obs"][0]["last_stride"] == 0, r["obs"]


class TestStackOutsideTransparent:
    """★硬约束：权重加载栈**外** ⟹ 完全透明（KV 真搬不能被影响）。"""

    def test_copy_outside_stack_really_copies(self):
        """栈外 `copy_` ⟹ **真搬**（dst 被覆盖）⟹ KV/索引拷贝不受影响。"""
        body = (
            "dst = torch.zeros(4, dtype=torch.float32)\n"
            "src = torch.ones(4, dtype=torch.float32)\n"
            "dst.copy_(src)\n"
            "OBS.append({'dst': dst.tolist()})\n"
        )
        r = _run_case(body)
        assert r["obs"][0]["dst"] == [1.0, 1.0, 1.0, 1.0], (
            "栈外 copy_ 必须真搬（dst 应被覆盖）: " + str(r["obs"]))
        assert r["stats"]["calls"] == 0, r

    def test_contiguous_outside_stack_no_record(self):
        """栈外 `.contiguous()` ⟹ 走原实现（零短路记录）。"""
        body = "x = torch.zeros(8, 4, dtype=torch.int8); y = x.contiguous()\n"
        r = _run_case(body)
        assert r["stats"]["calls"] == 0, r

    def test_empty_like_outside_stack_no_record(self):
        """栈外 `empty_like` ⟹ 走原实现（零短路记录）。"""
        body = "p = torch.zeros(8, 4); e = torch.empty_like(p)\n"
        r = _run_case(body)
        assert r["stats"]["calls"] == 0, r


class TestDisabledSwitch:
    """`MOCK_FAST_WEIGHT_LOAD=0` ⟹ 完全装不上，零短路。"""

    def test_disabled_install_false_and_no_shortcircuit(self):
        r = _run_case(
            "def load_weights():\n"
            "    d = torch.zeros(4); s = torch.ones(4); return d.copy_(s)\n"
            "d2 = load_weights()\n"
            "OBS.append({'dst': d2.tolist()})\n",
            enabled=False,
        )
        assert r["inst"] is False, r
        assert r["stats"]["calls"] == 0, r
        # 关闭 ⟹ 真搬
        assert r["obs"][0]["dst"] == [1.0, 1.0, 1.0, 1.0], r["obs"]


class TestInWeightLoadStackPredicate:
    """判据 `in_weight_load_stack()` 帧名匹配（含 v0.30 新增帧）。"""

    def test_predicate_false_at_top_level(self):
        """顶层调用 ⟹ False（运行期 KV/索引拷贝不误判）。"""
        r = _run_case("pass\n")
        assert r["in_wload"] is False, r

    def test_predicate_true_inside_load_weights(self):
        """栈内（帧名 `load_weights`）⟹ True。"""
        body = (
            "def load_weights():\n"
            "    OBS.append(wfl.in_weight_load_stack())\n"
            "load_weights()\n"
        )
        r = _run_case(body)
        assert r["obs"][0] is True, r["obs"]

    def test_predicate_true_inside_device_loading_context(self):
        """★v0.30 帧名 `device_loading_context` 被识别 ⟹ True。"""
        body = (
            "def device_loading_context():\n"
            "    OBS.append(wfl.in_weight_load_stack())\n"
            "device_loading_context()\n"
        )
        r = _run_case(body)
        assert r["obs"][0] is True, r["obs"]

    def test_predicate_true_inside_create_weights(self):
        """★权重创建结构性入口 `create_weights` 被识别 ⟹ True（两版通用判据）。"""
        body = (
            "def create_weights():\n"
            "    OBS.append(wfl.in_weight_load_stack())\n"
            "create_weights()\n"
        )
        r = _run_case(body)
        assert r["obs"][0] is True, r["obs"]

    def test_predicate_true_inside_get_weight(self):
        """★权重创建结构性入口 `get_weight` 被识别 ⟹ True（v0.23/v0.30 造权重必经）。"""
        body = (
            "def get_weight():\n"
            "    OBS.append(wfl.in_weight_load_stack())\n"
            "get_weight()\n"
        )
        r = _run_case(body)
        assert r["obs"][0] is True, r["obs"]

    def test_predicate_false_inside_load_model(self):
        """★回归门：`load_model` **不再**是判据帧（v0.23 启动回归根因）。

        模型 `__init__` 期在 `load_model` 栈上裸造运行期缓冲（如 v0.23
        `deepseek_v4.py:1082` 的 `_mtp_hidden_buffer`）**不得**被判为权重。
        """
        body = (
            "def load_model():\n"
            "    OBS.append(wfl.in_weight_load_stack())\n"
            "load_model()\n"
        )
        r = _run_case(body)
        assert r["obs"][0] is False, r

    def test_frame_list_excludes_load_model_and_includes_create_weights(self):
        """静态门：清单含 `create_weights`/`get_weight`、**不含** `load_model`。"""
        sys.path.insert(0, str(_MOCK))
        os.environ.pop("MOCK_AUTOLOAD", None)
        from mock_torch_npu import weight_fastload as _wfl
        frames = _wfl._WEIGHT_LOAD_FRAMES
        assert "create_weights" in frames, sorted(frames)
        assert "get_weight" in frames, sorted(frames)
        assert "load_model" not in frames, sorted(frames)
