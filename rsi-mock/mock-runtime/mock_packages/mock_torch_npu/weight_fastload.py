"""F15：权重加载「零拷贝」开关（``MOCK_FAST_WEIGHT_LOAD=1``）。

## 为什么需要（主人 2026-09-20 裁定 = 选项 A）

v2「写满方案」要求**结构参数全真值**（SR15）⟹ DSV4 的 MoE 权重张量 shape 巨大。
vllm 的加载器逐 expert 走

    vllm/model_executor/layers/fused_moe/layer.py:795
        expert_data.copy_(loaded_weight)          ← 真源码，不改

容器内实测：该 `copy_` **真搬**数据，总量约 **516GB**
（每 expert 48MB × 256 expert × 43 层；@300MB/s ≈ 30 分钟），
表现为"卡住不动"（TP=2 停 51%、**TP=1 也停** 67% ⟹ 不是 TP 同步，是数据量）。

★定位手段（值得记录）：**`faulthandler.dump_traceback_later` 定时 dump 各进程栈**
—— APIServer 在 `zmq.poll` 等 EngineCore 是正常的，"卡住"的真身是
Worker 进程的 `fused_moe/layer.py:795`（9 次 dump 同位置）。

## 主人裁定（2026-09-20）

> "**模型权重不需要真的申请**，但要能 mock kv cache……我觉得 kv cache 10G 内存都能接受。"

⟹ **权重不真申请、不真搬**；**KV cache 真申请、真搬**（主人要验卸载/传输）。
本模块**只作用于权重加载路径**，KV cache 路径**一行不碰**。

## 设计（为什么用"调用栈判据"而非"标记源张量"）

备选方案对照（容器内实测）：

| 方案 | 结论 |
|---|---|
| ① `MetaTensor`（doc29 SR14 原计划） | ❌ **不通**：`torch.empty(..., device="meta")` 可造、内存增量 0MB，但 `meta.npu()` / `copy_` 报 `NotImplementedError: Cannot copy out of meta tensor; no data!` |
| ② 源张量做 `stride=0` expand 视图 | ❌ **只省源端**：`expand(256,2048,4096).copy_` 仍需 0.291s —— 瓶颈在**目标端写入**（12GB/层），省不掉 |
| ③ **包装 `Tensor.copy_` + 调用栈判据**（本实现） | ✅ 调用次数不变、跳过真实写入 ⟹ 唯一同时满足"零开销 + 不改调用面"的方案 |

★**判据为什么必须是调用栈**：
- 全局改 `copy_` 会波及 **570 个调用点**（含 KV cache / MoE 计算 / 索引张量）
  ⟹ 绝不可行（会破坏 F2「KV 数据面真搬」决议）。
- 权重加载有**唯一可辨识的调用栈特征**（帧里出现 `model_loader` /
  `load_weights` / `_load_w2` 等），运行期 KV/索引拷贝的栈里**没有这些帧**
  ⟹ 判据精准、无副作用。

## 语义影响（为何合规）

- **调用次数完全不变**（`copy_` 仍被调用，只是立即返回）⟹ 对齐 SR15/C13
  "执行次数和硬件一样"。
- **shape / dtype / 目标张量分配完全不变** ⟹ 后续模型前向的形状契约不受影响。
- 只跳过"把零数据从 host 内存搬到 host 内存"这一纯搬运动作 ⟹
  对齐 C10「显存是逻辑记账值，不映射物理内存」的同源精神。
- 默认**关闭**（`MOCK_FAST_WEIGHT_LOAD` 未设或非 "1"）⟹ 真搬路径仍可跑、可对照。

★**KV cache 不受影响**（硬约束）：`initialize_kv_cache_tensors` 的
`torch.zeros(..., device=self.device)` 是**真申请**，且运行期 KV 拷贝的调用栈
不含权重加载帧 ⟹ 两个条件都不满足，本开关对其**完全透明**。

## F17：同源的第二处（权重**预处理期**）

`copy_` 之外还有一处真搬：`w8a8_dynamic.py:354`（MoE 的
`process_weights_after_loading`）

    layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()

容器实测：`(256,4096,4096) int8` 的 `.contiguous()` = **26.9 秒 / 真分配 4GB**；
43 层 × (w13+w2) ≈ **500GB / 40 分钟**（表现为 `Loading weights took` 之后卡住）。
`transpose` 返回视图（廉价，不动），只需短路 `contiguous` 的物化。
属性张量用**单元素 expand 视图**实现（保留 shape/dtype/device 契约）。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Callable

_installed = False

# 权重创建/加载调用栈的特征帧名（★保守：只在**明确是权重**时才短路）。
# 依据：vllm / vllm-ascend 在**权重创建与加载链路**上稳定出现的函数名 ——
#   - vllm/model_executor/model_loader/*.py: `load_weights` / `_get_weights_iterator`
#   - ★**权重创建的结构性入口**（CLAUDE.md 硬约束 #6 判据②）：`create_weights`
#     / `get_weight` —— 全仓调用点**只在层构造期**（vllm-ascend `ops/linear.py`
#     `ops/fused_moe/*.py` `vocab_parallel_embedding.py` 的 `__init__` →
#     `quant_method.create_weights` / `quant_method.get_weight` → `torch.empty`），
#     **运行期（`vllm/v1/`）零命中**（亲验 grep）。这是**两版通用**的判据。
#   - vllm/model_executor/layers/fused_moe/layer.py: `_load_w2` / `_load_w13`
#     / `_load_model_weight_or_group_weight_scale`（v0.23 加载期专用帧）
#   - vllm/model_executor/layers/linear.py / vocab_parallel_embedding.py:
#     `weight_loader`
# 运行期的 KV cache 拷贝 / 索引张量拷贝栈里**不含**这些名字。
_WEIGHT_LOAD_FRAMES = frozenset({
    # --- ★权重创建的结构性入口（两版通用，取代过宽的 `load_model`）---
    # 判据依据（硬约束 #6 判据②"结构性入口"）：`create_weights` / `get_weight`
    #   **只在** vllm-ascend 量化方法**创建权重张量**时出现在栈上：
    #     v0.23: `fused_moe_0_23_0.py:273` / `ops/linear.py:332` /
    #            `method_adapters.py:51` → `quant_method.create_weights` →
    #            `methods/w8a8_dynamic.py` `get_weight` → `torch.empty`
    #     v0.30: `method_adapters.py:286/99` → `quant_method.get_weight` →
    #            `methods/w8a8/w8a8_dynamic.py:159/163/166` → `torch.empty`
    #   ⟹ 两版的 MoE `w13_weight`/`w2_weight`、Linear `weight` 等**真权重**都走它，
    #      而**运行期缓冲**（如 v0.23 `deepseek_v4.py:1082` 的 `_mtp_hidden_buffer`，
    #      在模型 `__init__` 里**裸造** `torch.empty`，**不经** create_weights/
    #      get_weight）**不经过** ⟹ 精准区分"权重" vs "运行期缓冲"。
    # ★**为什么删 `load_model`**（2026-10-13，v0.23 启动回归根因）：`load_model`
    #   是**模型构造/加载的过宽过程帧**——它在栈上时，模型 `__init__` 里的**运行期
    #   缓冲**也被判为"权重"，`≥64 MiB` 者（v0.23 `_mtp_hidden_buffer` =
    #   4096×16384×2 = **128 MiB**）被短路成 **stride=0 expand 视图**，运行期
    #   `:1152 self._mtp_hidden_buffer[:n].copy_(...)` 写该视图 ⟹
    #   `RuntimeError: more than one element of the written-to tensor refers to a
    #   single memory location` ⟹ **P 引擎起不来**（v0.23 regress E2E 全 FAIL）。
    #   ★教训：「帧名过宽 + 尺寸阈值」会**误判语义**（把运行期缓冲当权重）⟹ 违反
    #   硬约束 #6；改用结构性入口判据后，两版真权重仍被短路、运行期缓冲不再误伤。
    "create_weights",
    "get_weight",
    # --- 加载期（F15）---
    "load_weights",
    "_load_w2",
    "_load_w13",
    "weight_loader",
    "_load_model_weight_or_group_weight_scale",
    "_get_weights_iterator",
    "safetensors_weights_iterator",
    # --- 权重预处理期（F17）---
    # `base_loader.py:80` `process_weights_after_loading(model, ...)` 里
    # `w8a8_dynamic.py:354` 做 `w13_weight.data.transpose(1,2).contiguous()`
    # —— ★容器实测：单层 `(256,4096,4096) int8` 的 `.contiguous()` 需 **26.9 秒 /
    #   真分配 4GB**，43 层 × (w13+w2) ≈ **500GB / 40 分钟**（与 F15 同源）。
    "process_weights_after_loading",
    "ascend_process_weights_after_loading",
    # vllm-ascend method_adapters 的转发层（栈里会经过）
    "maybe_trans_nz",
    "_should_trans_nz",
    # --- v0.30 新增：device_loading_context（F15 同源，第三处）---
    # `vllm/model_executor/model_loader/utils.py` 的 `device_loading_context.__exit__`
    # 对每个「原在 CPU」的参数做：
    #     p.data = torch.empty_like(p.data, device="cpu", pin_memory=...).copy_(p.data)
    # ★真机：参数在 NPU ⟹ `p.device.type=="cpu"` 仅少数 UVA-offload 参数成立 ⟹ 循环小。
    # ★mock：target_device="npu"（真 vllm-ascend platform.py device_type="npu"）
    #   ⟹ 首行 `if target_device.type=="cpu": yield; return` **不生效** ⟹ 参数全在 CPU
    #   ⟹ 全部进 cpu_params ⟹ 每参数真 `empty_like`（真分配）+ `copy_`（真拷贝）
    #   ⟹ 单 worker 权重内存翻倍 ⟹ P+D 双实例超 cgroup ⟹ **OOM kill**（v0.30 实测）。
    # ★生成器帧：`__exit__` 的 finally 体执行时，`device_loading_context` 生成器帧
    #   自身**仍在栈上**（非 yield 挂起恢复），故帧名判据可见。
    #   （注：此处的 `copy_` 短路依赖本帧名，**不依赖**调用者 `load_model` 帧 —— 该帧名
    #   已于 2026-10-13 因 v0.23 启动回归被移出清单。）
    "device_loading_context",
})


def enabled() -> bool:
    """开关是否打开（``MOCK_FAST_WEIGHT_LOAD=1``）。"""
    return os.environ.get("MOCK_FAST_WEIGHT_LOAD", "0") == "1"


def in_weight_load_stack(depth_limit: int = 40) -> bool:
    """当前调用栈是否处于权重加载上下文（帧名匹配特征集合）。

    ★公开接口（层 3 `big_op_watchdog` 复用同一判据的唯一源，避免两份定义漂移）。

    Args:
        depth_limit: 向上遍历的栈深上限（防极端深栈开销；默认 40）。

    Returns:
        True 表示当前栈里出现权重加载特征帧。
    """
    frame = sys._getframe(1)
    depth = 0
    while frame is not None and depth < depth_limit:
        if frame.f_code.co_name in _WEIGHT_LOAD_FRAMES:
            return True
        frame = frame.f_back
        depth += 1
    return False


def _in_weight_load_stack() -> bool:
    """内部别名（保留旧调用点，语义同 :func:`in_weight_load_stack`）。"""
    return in_weight_load_stack()


def install() -> bool:
    """包装 ``torch.Tensor.copy_``（幂等）。开关关闭时不做任何事。

    Returns:
        True 表示已包装（开关打开且首次安装）。
    """
    global _installed
    if _installed:
        return True

    if not enabled():
        return False

    import torch

    if getattr(torch.Tensor.copy_, "_mock_fast_weight", False):
        _installed = True
        return True

    orig_copy: Callable = torch.Tensor.copy_

    def _patched_copy(self, src, *args, **kwargs):
        # ★只在权重加载栈里短路；其余（KV cache / 索引 / MoE 计算）走原实现
        if _in_weight_load_stack():
            _record_skip(self, src)
            # ★2026-10-20（任务 #407）：登记目标为「真机 NPU 语义」。hc_head/
            #   hc_attn_fn 等权重是 `torch.empty(hc_mult, hc_dim)` 在模型 `__init__`
            #   直造 + `load_weights` 里 `param.data.copy_` 加载（docs/50-44 §4.3
            #   实测：该 F.linear 真机归 NPU、mock 曾 CPU 真算）。短路返回的是
            #   `self`（目标 param storage）—— 必须在这里登记，`std_op_npu_guard`
            #   后续才能拦到消费它的裸 torch 大算子。
            try:
                from mock_torch_npu import std_op_npu_guard as _stdnpug
                _stdnpug.mark_npu_semantic(self)
            except Exception:  # noqa: BLE001 - 守卫缺位不阻断权重路径
                pass
            return self
        return orig_copy(self, src, *args, **kwargs)

    _patched_copy._mock_fast_weight = True      # type: ignore[attr-defined]
    _patched_copy._mock_orig = orig_copy        # type: ignore[attr-defined]
    torch.Tensor.copy_ = _patched_copy          # type: ignore[assignment]

    # ★F17：权重预处理期的 `.contiguous()` 物化（`w8a8_dynamic.py:354`
    #   `w13_weight.data.transpose(1,2).contiguous()`）—— 容器实测单层
    #   `(256,4096,4096) int8` 需 26.9s / 真分配 4GB ⟹ 43 层 ≈ 500GB/40min。
    #   `transpose` 返回视图（廉价，不动），只需短路 `contiguous` 的**物化**。
    _install_contiguous_patch(torch)

    # ★v0.30：`device_loading_context.__exit__` 的 `empty_like` 真分配（权重翻倍 ⟹ OOM）。
    #   见 `_WEIGHT_LOAD_FRAMES` 内 `device_loading_context` 注释与
    #   `_install_empty_like_patch` docstring。
    _install_empty_like_patch(torch)

    # ★v0.30+：`torch.empty/zeros/ones/full` 造的权重（层 3 watchdog 抓出的漏拦截）。
    #   见 `_install_factory_patch` docstring（`w8a8/w8a8_dynamic.py:163 get_weight`
    #   用 `torch.empty` 造 MoE 专家权重，实测 172 次 × 2 GiB）。
    _install_factory_patch(torch)

    _installed = True
    return True


def _cheap_like(t) -> Any:
    """造一个 **shape/dtype/device 与 ``t`` 相同但廉价** 的张量。

    ★语义（为何安全）：权重数据在 mock 下**不真申请**（主人 2026-09-20 裁定）；
    产物只用于"喂"后续算子，而算子同样是 mock ⟹ 数值无意义。
    这里保留 **shape / dtype / device** 三项契约（C15 算子返回契约），
    底层存储复用**最后一维**的 expand 视图 ⟹ 真分配 = ``shape[-1]`` 个元素
    （相对 GB 级权重可忽略），且**最后一维 stride=1**（见下）。

    ★为什么底层是 ``shape[-1]`` 而非单元素（2026-10-15 修复，GLM 启动阻塞根因）：
    原实现用 ``torch.zeros(1).expand(shape)`` ⟹ **全维 stride=0**。GLM 走 w4a8c8
    量化，``process_weights_after_loading_modelslim`` 末尾 ``pack_to_int32``
    （``w4a8.py:644``）对权重执行 ``weight.view(torch.int32)``——torch 要求
    **最后一维 stride==1** 才能做不同元素尺寸的 view 转换，stride=0 直接抛
    ``RuntimeError: self.stride(-1) must be 1 to view Char as Int ... but got 0``
    ⟹ GLM 引擎起不来（DSV4 走 w8a8，不经 ``pack_to_int32`` ⟹ 从未暴露）。
    ★真机权重是 contiguous（stride(-1)==1）⟹ 这是 **mock 保真度缺口**（把
    contiguous 权重模拟成 stride=0 视图，破坏了依赖末维 stride 的真源码算子）。
    改为 ``torch.zeros(shape[-1]).expand(shape)`` ⟹ 末维 stride=1、其余维 0
    （足够支持 ``view(dtype)`` + 不破坏 expand 廉价性）；实测可过 ``pack_to_int32``。
    ★层 3 watchdog 的 ``_real_nbytes``（``untyped_storage().nbytes()``）判据不受
    影响：新底层 storage = ``shape[-1]`` 元素（KB 级），仍远低于 64 MiB / 1 GiB
    阈值 ⟹ 仍被识别为"真·廉价"，不会误报大操作。
    """
    import torch

    try:
        shape = tuple(t.shape)
        one = _cheap_ones(shape, t.dtype)
        if one is None:
            return None
        return one.expand(shape)
    except Exception:  # noqa: BLE001 - 极端 dtype/shape 回落真物化
        return None


# 廉价视图"末维 stride=1"的**上限**（元素数，默认 4M ≈ 4 MiB int8）。
#
# ★为什么设上限（2026-10-15）：末维 stride=1 是 GLM `pack_to_int32` 的
#   `.view(torch.int32)` 前提（见 `_cheap_like`）。但**一维大张量**（如
#   `torch.empty(100_000_000)`）的"末维"就是全体 ⟹ 若也给它 stride=1 就
#   等于真分配 100M 元素 ⟹ **廉价性丢失**。而所有 `view(dtype)` 调用点
#   （w4a16/w4a8/fp8）作用对象都是**多维**量化权重（末维 = hidden/intermediate，
#   KB~MB 级）⟹ 一维超阈张量**不会**走 view 链。故：末维 ≤ 上限 ⟹ stride=1
#   （支持 view，廉价）；末维 > 上限 ⟹ 退回单元素 stride=0（保持廉价，不伤害
#   一维大张量场景）。
_CHEAP_LASTDIM_MAX_ELEMS = 4 << 20  # 4M 元素


def _cheap_ones(shape: tuple, dtype) -> Any:
    """按形状造廉价底层一维张量。

    规则（见 `_CHEAP_LASTDIM_MAX_ELEMS` 注释）：
    - **多维且末维 ∈ (0, 上限]** ⟹ 造末维长度（stride=1）⟹ 支持 ``view(dtype)``
      且底层仅 ``shape[-1]`` 元素（多维权重末维 ≪ 总大小 ⟹ 仍廉价）。
    - **一维 / 标量 / 末维超上限** ⟹ 造单元素（stride=0，全维廉价）。
      ★一维张量绝不走 ``view(dtype)`` 链（亲验：w4a16/w4a8/fp8 的 ``view`` 全作用
      于多维量化权重）⟹ 无需末维连续，保持单元素廉价即可（不伤害 watchdog 判据）。

    返回 ``None`` 表示无法构造（调用方回落真物化）。
    """
    import torch

    try:
        if len(shape) < 2:
            # 一维 / 标量：单元素（全维 stride=0，廉价）
            one = torch.zeros(1, dtype=dtype, device="cpu")
        else:
            last = int(shape[-1])
            if 0 < last <= _CHEAP_LASTDIM_MAX_ELEMS:
                # 多维：末维 stride=1（支持 view(dtype)），其余维靠 expand 补 stride=0
                one = torch.zeros(last, dtype=dtype, device="cpu")
            else:
                one = torch.zeros(1, dtype=dtype, device="cpu")
        # ★2026-10-20（任务 #407）：登记「真机 NPU 语义」。权重在真机存于 NPU，
        #   mock 用廉价 expand 视图替身 —— 凡消费它的裸 torch 大算子（F.linear/
        #   matmul…）真机落 NPU，mock 必须经 `std_op_npu_guard` 拦截（docs/50-44）。
        #   登记底层 storage（expand/transpose 视图共享 data_ptr，跨视图仍命中）。
        try:
            from mock_torch_npu import std_op_npu_guard as _stdnpug
            _stdnpug.mark_npu_semantic(one)
        except Exception:  # noqa: BLE001 - 守卫缺位不阻断权重路径
            pass
        return one
    except Exception:  # noqa: BLE001
        return None


def _install_contiguous_patch(torch_mod) -> None:
    """包装 ``Tensor.contiguous``（幂等）：权重预处理栈里返回廉价等形张量。"""
    if getattr(torch_mod.Tensor.contiguous, "_mock_fast_weight", False):
        return

    orig_contig: Callable = torch_mod.Tensor.contiguous

    def _patched_contiguous(self, *args, **kwargs):
        if _in_weight_load_stack():
            cheap = _cheap_like(self)
            if cheap is not None:
                _record_skip(self, self, kind="contiguous")
                return cheap
        return orig_contig(self, *args, **kwargs)

    _patched_contiguous._mock_fast_weight = True  # type: ignore[attr-defined]
    _patched_contiguous._mock_orig = orig_contig  # type: ignore[attr-defined]
    torch_mod.Tensor.contiguous = _patched_contiguous


def _install_empty_like_patch(torch_mod) -> None:
    """包装 ``torch.empty_like``（幂等）：权重加载栈里返回廉价等形张量。

    ★为什么必须包（v0.30 实测根因）：`device_loading_context.__exit__` 对每个参数
    做 ``torch.empty_like(p.data, device="cpu").copy_(p.data)``。`copy_` 已被短路
    （本模块），但 **`empty_like` 仍真分配**该形状的全部内存 ⟹ 单 worker 权重内存
    翻倍 ⟹ P+D 双实例 OOM。返回 ``_cheap_like``（单元素 expand 视图）即消除该分配，
    且**保留 shape/dtype/device 契约**（后续算子仍能"喂"到正确形状，对齐 C15）。

    ★只作用于**权重加载栈**（`_in_weight_load_stack`）；运行期的 KV/激活
    ``empty_like`` 栈里不含权重加载帧 ⟹ 完全透明（KV 真申请不受影响）。
    """
    if getattr(torch_mod.empty_like, "_mock_fast_weight", False):
        return

    orig_empty_like: Callable = torch_mod.empty_like

    def _patched_empty_like(t, *args, **kwargs):
        if _in_weight_load_stack():
            cheap = _cheap_like(t)
            if cheap is not None:
                _record_skip(t, t, kind="empty_like")
                return cheap
        return orig_empty_like(t, *args, **kwargs)

    _patched_empty_like._mock_fast_weight = True  # type: ignore[attr-defined]
    _patched_empty_like._mock_orig = orig_empty_like  # type: ignore[attr-defined]
    torch_mod.empty_like = _patched_empty_like  # type: ignore[assignment]


def _install_factory_patch(torch_mod) -> None:
    """包装工厂族 ``torch.empty/zeros/ones/full``（幂等）：权重栈里返回廉价等形张量。

    ★为什么必须包（v0.30 实测根因，**层 3 watchdog 抓出**）：v0.30 的 w8a8 MoE
    权重在 ``w8a8/w8a8_dynamic.py:163`` ``get_weight`` 用 **`torch.empty`**（不是
    `empty_like`）造专家权重：

        param_dict["w13_weight"] = torch.empty(
            num_experts, 2*intermediate_size_per_partition, hidden_sizes, dtype=torch.int8)

    真几何下 `num_experts=256`、`hidden=4096`、`intermediate=2048` ⟹ **单张 2 GiB**；
    实测容器 regress 账本 **172 次 `torch.empty` × 2 GiB ≈ 344 GiB 真分配**
    （`in_wload_stack=True`）⟹ 层 1 只包了 `empty_like` ⟹ **漏拦截**。
    （此前层 1 未包 `torch.empty`，因为 v0.23 的权重路径走 `empty_like`；v0.30 引入
    `torch.empty` 形态 ⟹ 正是层 3「面向未来」要兜的洞。）

    ★语义：与 `empty_like`/`copy_`/`contiguous` 完全一致——**权重栈内**返回
    ``_cheap_like``（单元素 expand 视图，**保留 shape/dtype/device**）；栈外（运行期
    KV/激活）**完全透明**（KV 真申请不受影响）。

    ★签名解析：`torch.empty(*size, dtype=..., device=..., ...)` 的 `size` 既可为
    多个位置参数，也可为单个 tuple/list ⟹ 归一化取出 shape；`dtype` 缺省用
    `torch.get_default_dtype()`；`device` 缺省 CPU。
    """
    for fname in ("empty", "zeros", "ones", "full"):
        orig = getattr(torch_mod, fname, None)
        if orig is None or getattr(orig, "_mock_fast_weight", False):
            continue

        def _make(orig_fn: Callable, name: str) -> Callable:
            def _patched(*args, **kwargs):
                if _in_weight_load_stack():
                    cheap = _cheap_from_factory_args(args, kwargs, name)
                    if cheap is not None:
                        _record_skip(cheap, cheap, kind=name)
                        return cheap
                return orig_fn(*args, **kwargs)

            _patched._mock_fast_weight = True  # type: ignore[attr-defined]
            _patched._mock_orig = orig_fn  # type: ignore[attr-defined]
            return _patched

        setattr(torch_mod, fname, _make(orig, fname))


# 工厂短路的最小字节阈值（默认 64 MiB）：**只有超大张量**才短路成廉价视图。
#
# ★为什么必须设（2026-10-12 实测血案）：`torch.empty`/`full` 造的小张量是**可写
#   目标**（如 `expert_map_manager.py:77` `expert_map = torch.full((256,), -1)` 随后
#   `expert_map[a:b] = torch.arange(...)`）。若把它们也短路成 `expand` 视图（stride=0、
#   storage=1），**slice 写入立即失败**：
#       RuntimeError: more than one element of the written-to tensor refers to a
#       single memory location. Please clone() the tensor before performing the operation.
#   ⟹ 容器引擎起不来（Worker 崩）。大张量（如 MoE 权重 2 GiB）同理**若被写**也会失败，
#   但实测其填充走 `copy_`（已被本模块短路，不真写）⟹ 大张量短路是安全的。
#   小张量（元数据/索引/map）通常就地写入 ⟹ 必须**真分配**（保留可写性）。
# ★阈值远小于权重（GB 级）、远大于元数据（KB 级）⟹ 区分度足。
_FACTORY_MIN_BYTES = 64 << 20  # 64 MiB


def _cheap_from_factory_args(args: tuple, kwargs: dict, name: str) -> Any:
    """从工厂族调用参数解析 shape/dtype，造廉价等形张量（解析失败回落 None）。

    ★**只对超阈大张量**短路（`_FACTORY_MIN_BYTES`）——小张量是"可写元数据"，
    短路成 expand 会导致 slice 写入失败（见 `_FACTORY_MIN_BYTES` 注释）。

    ★size 形态（实测修正：不能只看 args[0]）：
    - `torch.empty(2, 3, 4)` ⟹ size 是**多个位置参数**（全为 int/可迭代）
    - `torch.empty((2, 3, 4))` / `torch.empty(size=(2,3,4))` ⟹ size 是单个 tuple
    - `torch.full(size, fill_value)` ⟹ **args[0]=size, args[1]=fill（忽略 fill）**
    - `torch.full((2,3), 5.0)` 之后无更多位置参数（dtype/device 均为 kw）
    """
    import torch

    try:
        if name == "full":
            size_args = tuple(args[:1])  # 只第 0 参是 size；args[1] 是 fill
        else:
            size_args = tuple(
                a for a in args if isinstance(a, (int, tuple, list, torch.Size))
            )
        if not size_args:
            size = kwargs.get("size")
            if size is None:
                return None
            size_args = (size,)
        # 归一化：单个 int ⟹ 一维；单个 tuple/list ⟹ 该 tuple；多个 int ⟹ 逐项
        if len(size_args) == 1 and isinstance(size_args[0], int):
            shape = (int(size_args[0]),)
        elif len(size_args) == 1 and isinstance(size_args[0], (tuple, list, torch.Size)):
            shape = tuple(int(s) for s in size_args[0])
        else:
            shape = tuple(int(s) for s in size_args)
        dtype = kwargs.get("dtype") or torch.get_default_dtype()
        # ★大小判据：算出逻辑字节数，未超阈 ⟹ 不短路（保留可写性）
        numel = 1
        for s in shape:
            numel *= s
        try:
            esize = torch.empty(0, dtype=dtype).element_size()  # 只取 dtype 的 element_size
        except Exception:  # noqa: BLE001
            esize = 1
        if numel * esize < _FACTORY_MIN_BYTES:
            return None
        # ★末维 stride=1（见 `_cheap_like` / `_cheap_ones` docstring：GLM w4a8
        #   `pack_to_int32` 依赖 ``weight.view(torch.int32)`` 的末维 stride==1；
        #   末维超 `_CHEAP_LASTDIM_MAX_ELEMS` 的一维大张量退回单元素）
        one = _cheap_ones(shape, dtype)
        if one is None:
            return None
        return one.expand(shape)
    except Exception:  # noqa: BLE001 - 解析失败回落真物化
        return None


# --- 记账（供测试/校验器观测"跳过了多少次、省了多少字节"）---

_SKIPPED_CALLS = 0
_SKIPPED_BYTES = 0
_SKIPPED_BY_KIND: dict = {}


def _record_skip(dst: Any, src: Any, kind: str = "copy_") -> None:
    """记录一次被短路的权重数据搬运（★不参与任何业务判断，只供观测）。"""
    global _SKIPPED_CALLS, _SKIPPED_BYTES
    _SKIPPED_CALLS += 1
    _SKIPPED_BY_KIND[kind] = _SKIPPED_BY_KIND.get(kind, 0) + 1
    try:
        nbytes = int(dst.numel()) * int(dst.element_size())
        _SKIPPED_BYTES += nbytes
    except Exception:  # noqa: BLE001 - 观测失败不影响主流程
        pass


def stats() -> dict:
    """返回短路统计（``calls`` / ``bytes`` / ``gb`` / ``by_kind``）。"""
    return {
        "calls": _SKIPPED_CALLS,
        "bytes": _SKIPPED_BYTES,
        "gb": _SKIPPED_BYTES / 2**30,
        "by_kind": dict(_SKIPPED_BY_KIND),
    }


def is_installed() -> bool:
    """是否已完成包装（开关打开）。"""
    return _installed