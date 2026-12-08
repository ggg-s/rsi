"""裸 torch 标准大算子「NPU 语义」守卫（任务 #407 / docs/50-44）。

## 解决的问题（违反宗旨的漏网点）

真机在 NPU 上执行的计算，mock 绝不该在 CPU 真算。但 mock 三层拦截
（weight_fastload / vllm_custom_ops / big_op_watchdog）只覆盖：
- 权重**物化**（大分配）
- vllm 自定义算子（`torch.ops.vllm.*`/`torch.ops._C_ascend.*`）

而 vllm 模型代码里有大量权重运算**直接用裸 torch 标准算子**
（`F.linear` / `torch.matmul` / `mm` / `bmm` …），真机这些张量在 NPU 上
（权重在 NPU），mock 却因权重是「廉价 expand 视图」而在 **CPU 真算完整 GEMM**
（探针实证：expand 视图参与 matmul 不省 FLOP）。

典型漏网点（容器 regress 档真跑探针，docs/50-44 §3.3）：
1. **lm_head** 每步 logits 投影 `F.linear(hidden, lm_head.weight)` → 22 次/请求；
2. **hc_head** `deepseek_v4.py:1096` `F.linear(x, hc_fn)`；
3. **RoPE 缓存** `rope_dsv4.py:183` `einsum("i,j->ij", arange(npu), inv_freq)`（构造期）。

## 判据（语义上下文，非名字清单 — 对齐 CLAUDE.md 硬约束 #6）

- **标记**（结构性）：mock 造的「真机 NPU 语义」张量（权重视图 / `device="npu"`
  工厂产物），把它们底层 storage 的 `data_ptr` 登记到 `_MOCK_NPU_STORAGES`。
- **拦截**：裸 torch 大算子的**任一输入** storage `data_ptr` ∈ 集合 ⟹ 真机落 NPU
  ⟹ 不真算，返回同 shape/dtype/device 的 `zeros`（mock 数值不关心，vllm 照常 argmax）。
- **放行**：输入全为普通 CPU 张量（position_ids / 调度 / 统计）⟹ storage 不在集合
  ⟹ 真机落 CPU ⟹ 照跑。
- **op 名集合**只是「被包对象」，不是「判据」。

## 安全边界

- 只拦「计算类」（linear/matmul/mm/bmm/einsum/add/mul），不碰 memcpy/搬运
  （L4/CV1 内容校验关注域）。
- 输出 shape 按 op 语义推导（F.linear 用 weight.shape[0] 作 out_features；
  matmul 用 torch broadcasting 规则；einsum 解析方程推导输出 —— 无法解析则
  回落真算保功能）。
- 大操作阈值：输出 numel < `MOCK_BIGOP_STD_THRESH_NUMEL`（默认 4096）不拦
  （小算子代价可忽略，避免过度包装）。
- 模式：默认强拦（`MOCK_BIGOP_STD_GUARD=1`）；`2` = 只记账不拦（诊断）；
  `0` = 完全关闭。

## ★档 C（同结构结果缓存，#512，2026-10-28）正确性论证

守卫输出**恒 zeros** ⟹ 结果与输入无关 ⟹ 同一步内对同 (shape, dtype, device)
的多次拦截，结果必然相同 ⟹ `_STEP_CACHE` 把第 2..N 次调用降为一次 O(1) 查询。

- **风险面 = skip-zero（B）的超集、同集**：B 开时池命中本就返回同一 buffer 且
  不清零；C 命中只是再跳过池查与 zero_。C 不引入**新的**对象共享风险。
- **步内共享安全**：decode 步内被守卫的中途激活（qkv/attn_out/gate/up/down）
  仅被下游**只读**消费（作下一守卫输入 / reshape / max / argmax），真实代码无就地写；
  唯一就地写 `logits_processor.py:134 logits[..., -num_pad:] = -float("inf")`
  作用于 lm_head logits（(1, 129280)），该 shape 步内**唯一**（只有 lm_head 产生）
  ⟹ 无「同 shape 第二调用方」拿到被污染对象。
- **跨步残留无影响**：即便不调 `guard_step_boundary()`，跨步 C 命中拿到的
  logits 也被 `logits[..., -num_pad:] = -inf` **幂等地**再次覆盖相同 pad 位置、
  非 pad 位置保持 0，且 mock 值无意义（判据不依赖 argmax 内容）⟹ 对判据无影响。
- 并发/异步消费 zeros 场景必须 `MOCK_BIGOP_STD_POOL=0`（沿用池化既有前提）。
"""
from __future__ import annotations

import os
import torch
from typing import Any

_installed = False

# mock 造的「真机 NPU 语义」张量的底层 storage data_ptr 集合（结构性标记）
_MOCK_NPU_STORAGES: set[int] = set()

# 被包装的裸 torch 标准算子（被包对象集合；判据见模块 docstring）
# einsum += RoPE 频域缓存构造（`rope_dsv4.py:183` `einsum("i,j -> ij", arange(npu), inv_freq)`
# 输出 [1M, 32] = 128MB —— 真机归 NPU、mock 曾 CPU 真算；见 docs/50-44 §4.3 实测。
_OPS = ("matmul", "mm", "bmm", "add", "mul", "einsum")
_METHODS = ("matmul", "mm", "bmm", "add", "mul")
# ★#512：运算符 dunder 是模型主力入口（GLM 的 `x @ w` / `x + y` / `x * scale`
#   全部走 dunder，**不经** torch.mm/Tensor.add 显式名）——此前 dunder 无 wrap
#   ⟹ MoE 的 `@` 与残差 `+` 全真 CPU GEMM（稳态 decode forward 75 次 mm=153ms）。
#   `(name, sem)`：sem ∈ {matmul, ewise}，与 _METHODS 中同名方法同一守卫语义。
_DUNDERS = (
    ("__matmul__", "matmul"), ("__rmatmul__", "matmul"),
    ("__add__", "ewise"), ("__radd__", "ewise"), ("__iadd__", "ewise"),
    ("__sub__", "ewise"), ("__rsub__", "ewise"),
    ("__mul__", "ewise"), ("__rmul__", "ewise"),
    ("__truediv__", "ewise"),
)

# 一元逐元素计算算子（对 NPU 语义张量的大元素级运算也不真算）。
# 实例：RoPE 构造 `rope_dsv4.py:184-185` einsum 之后 `freqs.cos()/.sin()`
#   （[1M,32] 各 32M 元素三角运算，真机归 NPU）；守卫返回 zeros 且标记下游。
_UNARY_OPS = ("cos", "sin", "sqrt", "rsqrt", "exp", "log", "sigmoid",
              "tanh", "abs", "neg", "reciprocal")

# 大操作阈值：输出 numel 低于它不拦（小算子代价可忽略，避免过度包装）
_DEFAULT_THRESH_NUMEL = 4096
# 默认强拦（1）；2 = 只记账不拦（诊断）；0/-1 = 完全关闭
_DEFAULT_MODE = 1

_LEDGER_EVENTS = 0

# ★压税（#510，2026-10-26，主人 [id:a24sea]「把每层税压薄」）——两者默认开、env 可关：
#   (1) shape→numel 缓存：decode 43 层 shape 固定，命中率 >99%（省逐 op 乘积）；
#   (2) zeros 缓冲池：同 (shape,dtype,device) 复用单 buffer + 返回前 `zero_()`
#       保 0 语义 + storage 只在创建时 mark 一次（208k 次 mark → 每 shape 1 次）。
#   ★安全边界：pool 仅在**单 worker 顺序前向**假定下安全（mock decode 即此形态
#   —— 每步 op 输出被下一 op 消费后才到下一个同 shape 拦截，串行不交错）；
#   任何并发/异步消费 zeros 输出的场景必须 `MOCK_BIGOP_STD_POOL=0` 关掉。
_NUMEL_CACHE: dict[tuple, int] = {}
_RESULT_POOL: dict[tuple, Any] = {}
_POOL_HITS = 0
_POOL_SKIPS = 0
# ★压税可选项（#512 候选，2026-10-28）：跳过复用前 `zero_()`——实测证明对「只走
#   max/argmax 或会被原地下游重写」的输出，残留不影响判定；默认关（零风险零变化），
#   开启需经全量回归 + E2E 验证（真实 forward 确有 `logits[..., -n:] = -inf` 原地写
#   脏守卫 buffer 的路径，跳过清零只在残留不影响下游判据的分支安全）。
_POOL_SKIP_ZERO = False
_POOL_SKIP_ZERO_HITS = 0
# ★压税可选项（#512 档 C，2026-10-28）：同 (shape,dtype,device) 在本步内多次被拦 ⟹
#   结果恒 zeros（mock 值不关心）⟹ 第 2..N 次直接复用首次结果（O(1) dict 查），
#   跳过 `_pool_zeros`（池查 + 可选 zero_）整条结构链。默认关（零风险零变化）；
#   与 skip-zero（B）共享同一「对象复用」风险面（B 开时池命中本就返回同一 buffer
#   不清零），未引入新的共享风险；`guard_step_boundary()` 提供显式清空保干净。
_STEP_CACHE_ENABLED = False
_STEP_CACHE: dict[tuple, Any] = {}
_STEP_CACHE_HITS = 0


def _mode() -> int:
    raw = os.environ.get("MOCK_BIGOP_STD_GUARD", str(_DEFAULT_MODE))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MODE


def _threshold_numel() -> int:
    raw = os.environ.get("MOCK_BIGOP_STD_THRESH_NUMEL", str(_DEFAULT_THRESH_NUMEL))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_THRESH_NUMEL


def _ledger_path() -> str | None:
    p = os.environ.get("MOCK_BIGOP_STD_LEDGER", "")
    return p or None


def _pool_enabled() -> bool:
    raw = os.environ.get("MOCK_BIGOP_STD_POOL", "1")
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return True


def _pool_skip_zero() -> bool:
    """跳过复用前 `zero_()`（默认关；开启须经回归验证，见 `_POOL_SKIP_ZERO`）。"""
    raw = os.environ.get("MOCK_BIGOP_STD_POOL_SKIP_ZERO", "0")
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return False


def _step_cache_enabled() -> bool:
    """同 (shape,dtype,device) 步内结果复用（档 C，默认关）。"""
    raw = os.environ.get("MOCK_BIGOP_STD_STEP_CACHE", "0")
    try:
        return int(raw) == 1
    except (TypeError, ValueError):
        return False


def enabled() -> bool:
    m = _mode()
    return m in (1, 2)


def is_enforcing() -> bool:
    return _mode() == 1


def _is_compiling() -> bool:
    """Return True during torch.compile / TorchDynamo symbolic tracing.

    Under Dynamo tracing, tensors are FakeTensor/Proxy objects without real
    host memory addresses and mutating host-side sets (`_MOCK_NPU_STORAGES`)
    or calling `data_ptr()` breaks graph capture. Compile-time tracing already
    runs on FakeTensors (zero real CPU compute), so mock big-op guards must
    transparently pass through to `orig_fn`.
    """
    _comp = getattr(torch, "compiler", None)
    if _comp is not None and hasattr(_comp, "is_compiling"):
        return bool(_comp.is_compiling())
    _dyn = getattr(torch, "_dynamo", None)
    if _dyn is not None and hasattr(_dyn, "is_compiling"):
        return bool(_dyn.is_compiling())
    return False


def mark_npu_semantic(t: Any) -> None:
    """登记张量为「真机 NPU 语义」（结构性标记，幂等）。

    叫它的是 mock 两处造物主：
    - `weight_fastload._cheap_ones`（权重视图，lm_head/hc_head 等的权重）；
    - `npu_backend._patch_tensor_factory`（`device="npu"` 改写成 cpu 的产物，
      含 RoPE 的 `arange(device=npu)`）。

    登记对象 = **底层 storage**（storage 基址 = `data_ptr()`）：expand/transpose
    视图共享 storage，跨视图仍命中同一 data_ptr ⟹ 标记不因视图衍生而丢失。
    ★压税（#510）：直接 `t.data_ptr()`（= storage 基址，与 `untyped_storage().data_ptr()`
    恒等），省每次 `untyped_storage()` wrapper 对象创建。
    ★2026-10-29 #512「守卫缺口」：data_ptr 只在 `storage_offset==0` 时等于基址；
    view/reshape（如 GLM w4a8 gate 权重参与 GEMM 的 reshape 链）共享同一 storage
    但 data_ptr 带偏移 ⟹ 只登记 data_ptr 会漏判。故同 raw data_ptr 一并登记
    `untyped_storage().data_ptr()`（基址），view 参与运算仍命中。
    """
    if _is_compiling():
        return
    try:
        _MOCK_NPU_STORAGES.add(int(t.data_ptr()))
    except Exception:  # noqa: BLE001 - 非张量/无 storage 忽略
        return
    try:
        _MOCK_NPU_STORAGES.add(int(t.untyped_storage().data_ptr()))
    except Exception:  # noqa: BLE001 - 无 untyped_storage 忽略
        pass


# ★#512：模型 forward 上下文深度。NPU worker 单线程跑 forward ⟹ 单个全局
#   计数器即可（每进程隔离）。depth>0 时该进程内一切张量视为 NPU 语义 ⟹ 守卫
#   在模型 forward 内短路全部大算子（mm/@/add/…），**不依赖** data_ptr 标记在
#   中间激活链上的逐段传播（此前的 contract/param-mark 只在 mock op 输出或权重
#   上打标；GLM 部分中间张量来自真算子链、语义标记断链 ⟹ 75 次 mm 全真算）。
_MODEL_FWD_DEPTH = 0
_FRAME_PROF_DONE = 0


def model_fwd_depth_enter() -> None:
    global _MODEL_FWD_DEPTH
    _MODEL_FWD_DEPTH += 1


def model_fwd_depth_exit() -> None:
    global _MODEL_FWD_DEPTH
    if _MODEL_FWD_DEPTH > 0:
        _MODEL_FWD_DEPTH -= 1


def _is_npu_semantic(t: Any) -> bool:
    if _is_compiling():
        return False
    if _MODEL_FWD_DEPTH > 0:
        return True
    try:
        if int(t.data_ptr()) in _MOCK_NPU_STORAGES:
            return True
        # ★#512：data_ptr 带 storage_offset 的 view 落到 storage 基址再查（见 mark 注释）
        return int(t.untyped_storage().data_ptr()) in _MOCK_NPU_STORAGES
    except Exception:  # noqa: BLE001
        return False


def _has_npu_semantic_arg(args: tuple) -> bool:
    if _is_compiling():
        return False
    for a in args:
        if a is None:
            continue
        if isinstance(a, (list, tuple)):
            if _has_npu_semantic_arg(tuple(a)):
                return True
            continue
        # 快速路径：真 torch.Tensor 才查 storage（numpy/scalar 直接跳过，省 hasattr）
        if isinstance(a, torch.Tensor):
            if _is_npu_semantic(a):
                return True
        elif hasattr(a, "untyped_storage"):
            if _is_npu_semantic(a):
                return True
    return False


def _numel(shape) -> int:
    """算 numel（★压税 #510：shape→numel 缓存；decode 同模型 shape 固定 ⟹ 命中高）。"""
    key = tuple(shape)
    got = _NUMEL_CACHE.get(key)
    if got is not None:
        return got
    n = 1
    for s in key:
        n *= s
    if len(_NUMEL_CACHE) < 1024:
        _NUMEL_CACHE[key] = n
    return n


def _bcast_dims(a, b):
    """elementwise/matmul 批维度 broadcasting：逐维对齐（1 可扩），不可扩返回 None。"""
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + tuple(a)
    pb = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(pa, pb):
        if x == y:
            out.append(x)
        elif x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        else:
            return None
    return tuple(out)


def _matmul_out_shape(a, b):
    """推导 torch.matmul 输出 shape（标量/1D/2D + 批前导维）。"""
    ad, bd = tuple(a.shape), tuple(b.shape)
    if not ad:
        return bd if bd else ()
    if not bd:
        return ad
    if len(ad) == 1 and len(bd) == 1:
        return ()
    if len(ad) == 1 and len(bd) == 2:
        return (ad[0],)
    if len(ad) == 2 and len(bd) == 1:
        return (ad[0],)
    if len(ad) == 2 and len(bd) == 2:
        return (ad[0], bd[1])
    common = _bcast_dims(ad[:-2], bd[:-2])
    if common is None:
        return None
    return tuple(common) + (ad[-2], bd[-1])


# ★#512 诊断（MOCK_BIGOP_STD_PARAM_MARK_LOG=1 时，F.linear 未命中首 20 次落日志）。
#   用途：定位「param-mark 已登记 3172 张量但 W8A8_DYNAMIC 外 FLOAT 层 GEMM 不短路」
#   的 storage 归属 —— print weight 的 data_ptr/storage_ptr 是否真的落在 `_MOCK_NPU_STORAGES`。
_DEBUG_LINEAR_MISS_N = 0


def _dbg_linear_miss(inp: Any, w: Any) -> None:
    global _DEBUG_LINEAR_MISS_N
    if _DEBUG_LINEAR_MISS_N >= 200:
        return
    _DEBUG_LINEAR_MISS_N += 1
    try:
        x_d = tuple(inp.shape) if hasattr(inp, "shape") else type(inp).__name__
        if isinstance(w, torch.Tensor):
            wpx = int(w.data_ptr())
            wsx = int(w.untyped_storage().data_ptr())
            print(f"[guard] F.linear MISS x={x_d} w={tuple(w.shape)} {w.dtype} "
                  f"w_ptr={wpx} in_set={wpx in _MOCK_NPU_STORAGES} "
                  f"w_sto={wsx} sto_in={wsx in _MOCK_NPU_STORAGES}",
                  flush=True)
        else:
            print(f"[guard] F.linear MISS x={x_d} w=<{type(w).__name__}>", flush=True)
    except Exception:  # noqa: BLE001 - 诊断打点失败不影响主流程
        pass


def _guard_linear(orig_fn, args, kwargs):
    """`F.linear(input, weight, bias=None)`：任一输入带 NPU 语义 ⟹ 返回 zeros 同形。"""
    if _is_compiling():
        return orig_fn(*args, **kwargs)
    inp = args[0] if args else kwargs.get("input")
    w = args[1] if len(args) > 1 else kwargs.get("weight")
    if not _has_npu_semantic_arg((inp, w)):
        if os.environ.get("MOCK_BIGOP_STD_PARAM_MARK_LOG", "0") == "1":
            _dbg_linear_miss(inp, w)
        return orig_fn(*args, **kwargs)
    try:
        out_shape = tuple(inp.shape[:-1]) + (w.shape[0],)
        if _numel(out_shape) < _threshold_numel():
            return orig_fn(*args, **kwargs)
        return _result_like(out_shape, inp)
    except Exception:  # noqa: BLE001 - 推导失败回落真算（保功能）
        return orig_fn(*args, **kwargs)


def _guard_matmul(orig_fn, op_name, args, kwargs):
    """`torch.matmul(a, b)` 等：任一输入带 NPU 语义 ⟹ 返回 zeros 同形。"""
    if _is_compiling() or len(args) < 2:
        return orig_fn(*args, **kwargs)
    if not _has_npu_semantic_arg((args[0], args[1])):
        return orig_fn(*args, **kwargs)
    try:
        shape = _matmul_out_shape(args[0], args[1])
        if shape is None or _numel(shape) < _threshold_numel():
            return orig_fn(*args, **kwargs)
        return _result_like(shape, args[0])
    except Exception:  # noqa: BLE001
        return orig_fn(*args, **kwargs)


def _guard_ewise(orig_fn, op_name, args, kwargs):
    """add/mul：elementwise broadcasting 推导输出 shape。"""
    if _is_compiling() or len(args) < 2:
        return orig_fn(*args, **kwargs)
    a, b = args[0], args[1]
    if not _has_npu_semantic_arg((a, b)):
        return orig_fn(*args, **kwargs)
    try:
        shape = _bcast_dims(tuple(a.shape), tuple(b.shape))
        if shape is None or _numel(shape) < _threshold_numel():
            return orig_fn(*args, **kwargs)
        return _result_like(shape, a)
    except Exception:  # noqa: BLE001
        return orig_fn(*args, **kwargs)


def _einsum_out_shape(eq, operands):
    """解析 einsum 方程推导输出 shape；无法确定 ⟹ 返回 None（回落真算）。

    只支持：无 ellipsis、下标为字母、显式 ``->`` 或隐式求和（出现恰一次的下标按序）。
    其余形态（含 ``...``/数字下标/列表输入）返回 None ⟹ 不拦（保功能优先）。
    """
    if not isinstance(eq, str) or "..." in eq:
        return None
    try:
        lhs, _, rhs = eq.partition("->")
        lhs = "".join(lhs.split())
        rhs = "".join(rhs.split())
        if not rhs:
            counts = {}
            for ch in lhs:
                if ch.isalpha():
                    counts[ch] = counts.get(ch, 0) + 1
            rhs = "".join(ch for ch in lhs if ch.isalpha() and counts.get(ch) == 1)
        parts = [p for p in lhs.split(",") if p]
        if len(parts) != len(operands):
            return None
        op_dims = [dict(zip(p, tuple(op.shape))) for p, op in zip(parts, operands)]
        out = []
        for ch in rhs:
            if not ch.isalpha():
                return None
            dim = None
            for d in op_dims:
                if ch not in d:
                    continue
                v = int(d[ch])
                if v != 1 and dim not in (None, v):
                    return None
                dim = v if dim is None else dim
            out.append(dim if dim is not None else 1)
        return tuple(out)
    except Exception:  # noqa: BLE001 - 任何解析失败回落真算
        return None


def _guard_unary(orig_fn, op_name, t, args, kwargs):
    """一元逐元素（cos/sin/sqrt/…）：输入带 NPU 语义且大 ⟹ 返回 zeros 同形。"""
    if _is_compiling() or not _has_npu_semantic_arg((t,)):
        return orig_fn(t, *args, **kwargs)
    try:
        if _numel(tuple(t.shape)) < _threshold_numel():
            return orig_fn(t, *args, **kwargs)
        return _result_like(tuple(t.shape), t)
    except Exception:  # noqa: BLE001
        return orig_fn(t, *args, **kwargs)


def _guard_einsum(orig_fn, args, kwargs):
    """`torch.einsum(eq, *operands)`：任一 operand 带 NPU 语义 ⟹ 返回 zeros 同形。"""
    if _is_compiling():
        return orig_fn(*args, **kwargs)
    if args and isinstance(args[0], str):
        eq, operands = args[0], args[1:]
    elif "equation" in kwargs:
        eq, operands = kwargs.get("equation"), args
    else:
        return orig_fn(*args, **kwargs)
    if not operands or not _has_npu_semantic_arg(tuple(operands)):
        return orig_fn(*args, **kwargs)
    try:
        shape = _einsum_out_shape(eq, operands)
        if shape is None or _numel(shape) < _threshold_numel():
            return orig_fn(*args, **kwargs)
        return _result_like(shape, operands[0])
    except Exception:  # noqa: BLE001
        return orig_fn(*args, **kwargs)


def _result_like(shape, ref):
    """造 zeros 同形 + (可选)记账。mock 数值不关心，vllm 照常 argmax。

    ★档 C（#512）：同一步内对同 (shape, dtype, device) 的多次拦截，结果恒
    zeros（mock 值不关心）⟹ 第 2..N 次直接复用首次结果（O(1) dict 查），跳过
    `_pool_zeros` 整条结构链（池查 + 可选 zero_）。正确性边界见模块 docstring
    「档 C」——与 skip-zero（B）共享同一对象复用风险面，**未引入新共享风险**；
    `guard_step_boundary()` 可显式清空保跨步干净。
    """
    global _LEDGER_EVENTS, _STEP_CACHE_HITS
    _LEDGER_EVENTS += 1
    # ★记账必须在**所有**返回路径之前（2026-11-04 修）：档 C 步内缓存命中时
    #   原实现直接 `return hit`，跳过了后面的 ledger 写入 ⟹ 同一步内重复 shape
    #   的算子**全部漏记**（压测 643 轮却零记账的根因之一）。记账是观察层，
    #   与「是否复用 buffer」正交，不能因性能短路而丢失。
    led = _ledger_path()
    if led:
        try:
            import json as _json
            import time as _time
            with open(led, "a", encoding="utf-8") as f:
                f.write(_json.dumps({
                    "event": "std_op_npu_guard",
                    "out_shape": list(shape),
                    "mode": "enforce" if is_enforcing() else "observe",
                    "cache_hit": bool(_step_cache_enabled()
                                      and (tuple(shape), str(ref.dtype),
                                           str(ref.device)) in _STEP_CACHE),
                    "ts": _time.time(),
                }, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass
    if _step_cache_enabled():
        key = (tuple(shape), str(ref.dtype), str(ref.device))
        hit = _STEP_CACHE.get(key)
        if hit is not None:
            _STEP_CACHE_HITS += 1
            return hit
        buf = _pool_zeros(shape, ref.dtype, ref.device)
        _STEP_CACHE[key] = buf
        return buf
    zero = _pool_zeros(shape, ref.dtype, ref.device)
    return zero


def guard_step_boundary() -> None:
    """可选显式步边界：清空档 C 步内结果缓存（buffer 归池，不销毁）。

    decode 单 worker 顺序前向下无边界用法经论证安全（残留对判据无影响，见模块
    docstring「档 C」）；多步/并发/可观测性敏感场景调用它保每步首见即干净。
    """
    _STEP_CACHE.clear()


def _pool_zeros(shape, dtype, device):
    """zeros 缓冲池（★压税 #510）：同 (shape,dtype,device) 复用单 buffer +
    返回前 `zero_()` 保 0 语义；storage 只在创建时 mark 一次。

    ★安全边界：仅在**单 worker 顺序前向**下安全（mock decode 即此形态 —— 每步
    op 输出被下一 op 消费后才到下一个同 shape 拦截，串行不交错；observe 模式
    真算被丢弃、下游读的仍是全 0 替身）。并发/异步消费 zeros ⟹ `MOCK_BIGOP_STD_POOL=0`。
    """
    global _POOL_HITS, _POOL_SKIPS, _POOL_SKIP_ZERO_HITS
    if not _pool_enabled():
        _POOL_SKIPS += 1
        zero = torch.zeros(shape, dtype=dtype, device=device)
        mark_npu_semantic(zero)
        return zero
    key = (tuple(shape), str(dtype), str(device))
    buf = _RESULT_POOL.get(key)
    if buf is None:
        buf = torch.zeros(shape, dtype=dtype, device=device)
        # ★继承「真机 NPU 语义」：被拦计算的真机结果在 NPU 上，替身 zeros 也是
        #   NPU 语义 ⟹ 下游对它的裸算子（如 RoPE `freqs.cos()/sin()`）也被拦。
        #   （缓冲池只 mark 一次，208k 次 mark → 每 shape 1 次。）
        mark_npu_semantic(buf)
        _RESULT_POOL[key] = buf
    else:
        _POOL_HITS += 1
        if not _pool_skip_zero():
            buf.zero_()  # 保 0 语义：防上一步同类输出残留污染本次
        else:
            _POOL_SKIP_ZERO_HITS += 1
    return buf


def stats() -> dict:
    return {"installed": _installed, "marked_storages": len(_MOCK_NPU_STORAGES),
            "mode": _mode(), "enforcing": is_enforcing(),
            "threshold_numel": _threshold_numel(), "guarded_events": _LEDGER_EVENTS,
            "pool_enabled": _pool_enabled(), "pool_hits": _POOL_HITS,
            "pool_entries": len(_RESULT_POOL), "pool_skips": _POOL_SKIPS,
            "pool_skip_zero": _pool_skip_zero(), "pool_skip_zero_hits": _POOL_SKIP_ZERO_HITS,
            "step_cache": _step_cache_enabled(), "step_cache_hits": _STEP_CACHE_HITS,
            "step_cache_entries": len(_STEP_CACHE)}


# =====================================================================
# ★★★#512「守卫缺口」修复第一步（2026-10-29）：worker 模型参数全量 NPU 语义登记
# =====================================================================
# GLM w4a8 前向 MoE gate 等 `F.linear(w)` 之所以放行真 CPU GEMM
# （py-spy 铁证：`default_unquantized_gemm` ~300ms/次、~6 次/请求 → tokens/sec
#  个位数），根因 = gate 权重/激活 storage 未登记 _MOCK_NPU_STORAGES（守卫只短路
#  DSV4 少数点：lm_head/hc_head）。此钩子在 worker `load_model` 完成后把整个
# self.model 的 parameters()/buffers() 一次性登记 ⟹「权重参与」的
# F.linear/matmul/mm/bmm（gate/attention/QKV/embedding-proj 全链）全命中短路。
# 纯语义上下文（真机本应 NPU 的权重被标记），非名字清单（对齐 CLAUDE.md 硬约束）；
# 幂等；**_WORKER_MARK_WRAPPED 保证 watch 线程只 wrap 一次即退**。
# 默认关（`MOCK_BIGOP_STD_PARAM_MARK=1` 开），开启须经全量回归 + 容器 E2E 验证。
_WORKER_MARK_WRAPPED = False


def install_worker_param_mark() -> bool:
    """gated 入口：启监视线程等 vllm_ascend 自身引导链加载后 wrap load_model。

    与 step-probe 同铁则：sitecustomize 早期**绝不主动 import vllm_ascend**
    （会以错误顺序拉起导入链触发 fused_moe circular import ⟹ 引擎启动即崩）。
    只读 sys.modules 轮询，惰性 wrap。
    """
    if os.environ.get("MOCK_BIGOP_STD_PARAM_MARK", "0") != "1":
        return False
    global _WORKER_MARK_WRAPPED
    if _WORKER_MARK_WRAPPED:
        return True
    import threading as _th
    import time as _time

    def _watch() -> None:
        global _WORKER_MARK_WRAPPED
        for _ in range(600):  # 最多 ~5 分钟窗口（GLM 加载 ~3 分钟内必达）
            import sys
            mod = sys.modules.get("vllm_ascend.worker.model_runner_v1")
            if mod is not None:
                runner = getattr(mod, "NPUModelRunner", None)
                if runner is not None:
                    try:
                        _wrap_worker_load_model(runner)
                        _WORKER_MARK_WRAPPED = True
                    except Exception as _e:  # noqa: BLE001
                        print(f"[guard] param mark wrap failed: "
                              f"{type(_e).__name__}: {_e}")
                    return
            _time.sleep(0.5)

    _th.Thread(target=_watch, daemon=True,
               name="worker_param_mark_watch").start()
    return True


# ★#512：模型 forward 上下文（depth±1）。
_FWD_CTX_WRAPPED = False


def install_model_fwd_context() -> bool:
    """包 NPUModelRunner._model_forward：进入/退出模型前向上下文（depth±1）。
    `_is_npu_semantic` 在 depth>0 时恒 True ⟹ 模型 forward 内的一切大算子
    （mm/@/add/mul/F.linear…）全部短路为 zeros 同形 —— 不依赖实际张量
    data_ptr 标记，天然覆盖整条激活链。
    幂等（_FWD_CTX_WRAPPED）；惰性 watch（等 vllm_ascend.worker.model_runner_v1
    就位）；随守卫默认开（enabled 时即调用，无独立开关）。"""
    global _FWD_CTX_WRAPPED
    if _FWD_CTX_WRAPPED:
        return True
    import threading as _th
    import time as _ti

    def _watch() -> None:
        global _FWD_CTX_WRAPPED
        deadline = _ti.monotonic() + 300
        while _ti.monotonic() < deadline:
            try:
                import sys
                _mod = sys.modules.get("vllm_ascend.worker.model_runner_v1")
                _cls = getattr(_mod, "NPUModelRunner", None) if _mod else None
                if _cls is not None:
                    _wrap_runner_model_fwd(_cls)
                    _FWD_CTX_WRAPPED = True
                    return
            except Exception:  # noqa: BLE001
                pass
            _ti.sleep(0.5)

    _th.Thread(target=_watch, daemon=True).start()
    return True


def _wrap_runner_model_fwd(runner_cls: Any) -> None:
    """以 execute_model 为模型前向边界设 depth（NPU 执行上下文）。

    ⚠ 不能只包 `_model_forward`：vllm_ascend 的 execute_model 有分支**直调
    `self.model(**kwargs)`（layerwise/run_model），不经 `_model_forward`，那类
    分支下 depth 恒 0、大算子仍真算（实测 decode step 280ms 不降）。包
    `execute_model` 必然覆盖全部模型计算（含 sample 的 torch 算子也归 mock
    「数值不关心」范畴）。幂等 + 与 `_model_forward` 也包一次（depth 对称进出）。
    """
    if getattr(runner_cls, "_mock_fwd_ctx_wrapped", False):
        return
    import functools

    def _mk_depth(attr: str) -> None:
        orig = getattr(runner_cls, attr, None)
        if orig is None:
            return

        @functools.wraps(orig)
        def _d(self: Any, *a: Any, **k: Any) -> Any:
            model_fwd_depth_enter()
            try:
                # ★#512 图化：**只能挂 _model_forward（模型输出真值边界）**，不能挂
                #   execute_model —— vllm v1 的 execute_model 返回值不是模型输出
                #   （实测恒 None，out=None 不缓存 → 每次真跑、无加速）。_model_forward
                #   返回 logits 张量/元组，才是真机 acl_graph 捕获 self.runnable 的对应点。
                if attr == "execute_model":
                    # ★瓶颈下钻：MOCK_FRAME_PROFILE=N 第 N 次 execute_model 做
                    #   函数级采样（跟踪执行轨迹），输出 /tmp/frame_profile.txt。
                    fpenv = os.environ.get("MOCK_FRAME_PROFILE", "0")
                    if fpenv != "0":
                        global _FRAME_PROF_DONE
                        _FRAME_PROF_DONE += 1
                        if _FRAME_PROF_DONE == int(fpenv):
                            from mock_torch_npu import frame_profiler

                            return frame_profiler.run(
                                lambda: orig(self, *a, **k), (), {})
                    return orig(self, *a, **k)
                if attr == "_model_forward":
                    try:
                        from mock_torch_npu import graph_capture as _gc

                        if os.environ.get("MOCK_DECODE_GRAPH_LOG") == "1":
                            print(f"[gcap] guard _model_forward branch en={_gc.enabled()}", flush=True)
                        cap = _gc.MockCapturedGraph.get()
                        return cap.dispatch(lambda: orig(self, *a, **k), a, k)
                    except Exception:  # noqa: BLE001 - 图化失败退化为原样真跑
                        return orig(self, *a, **k)
                return orig(self, *a, **k)
            finally:
                model_fwd_depth_exit()

        setattr(runner_cls, attr, _d)  # type: ignore[method-assign]

    _mk_depth("execute_model")
    _mk_depth("_model_forward")
    setattr(runner_cls, "_mock_fwd_ctx_wrapped", True)
    print("[guard] model_fwd_context installed", flush=True)


def _wrap_worker_load_model(runner_cls: Any) -> None:
    """包 NPUModelRunner.load_model：原加载完成后登记全模型参数/缓冲。幂等（类标记）。"""
    if getattr(runner_cls, "_mock_param_mark_wrapped", False):
        return
    import functools
    orig = getattr(runner_cls, "load_model", None)
    if orig is None:
        return

    @functools.wraps(orig)
    def _lm(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig(self, *args, **kwargs)
        try:
            n = _mark_model_params(getattr(self, "model", None))
            if os.environ.get("MOCK_BIGOP_STD_PARAM_MARK_LOG", "0") == "1":
                print(f"[guard] worker param mark: {n} tensors", flush=True)
        except Exception as _e:  # noqa: BLE001 - 标记失败不阻断加载
            print(f"[guard] param mark failed: {type(_e).__name__}: {_e}",
                  flush=True)
        return out

    runner_cls.load_model = _lm  # type: ignore[method-assign]
    setattr(runner_cls, "_mock_param_mark_wrapped", True)


def _mark_model_params(model: Any) -> int:
    """登记 model 全部参数/缓冲（含常见包装解一层），循环 `id` 去重。返回登记数。"""
    seen: set[int] = set()
    count = 0
    log_first = os.environ.get("MOCK_BIGOP_STD_PARAM_MARK_LOG", "0") == "1"
    logged = 0
    candidates = [model]
    for attr in ("_model", "module", "_module"):
        inner = getattr(model, attr, None) if model is not None else None
        if inner is not None and inner is not model:
            candidates.append(inner)
    for m in candidates:
        for tensors in ("parameters", "buffers"):
            try:
                for t in getattr(m, tensors, lambda: ())():
                    if id(t) in seen:
                        continue
                    seen.add(id(t))
                    mark_npu_semantic(t)
                    count += 1
                    if log_first and logged < 10:
                        logged += 1
                        print(f"[guard] mark #{count} shape={tuple(t.shape)} "
                              f"dtype={t.dtype} ptr={int(t.data_ptr())}",
                              flush=True)
            except Exception:  # noqa: BLE001 - 非 nn.Module 包装跳过
                pass
    return count


def install() -> bool:
    """包装裸 torch 标准算子（幂等）。默认强拦（mode=1）。"""
    global _installed
    if _installed:
        return True
    if not enabled():
        return False

    for name in _OPS:
        orig = getattr(torch, name, None)
        if orig is None or getattr(orig, "_mock_std_npu_wrapped", False):
            continue

        if name in ("add", "mul"):
            def _mk_ewise(orig_fn):
                def _wrapped(*a, **k):
                    return _guard_ewise(orig_fn, name, a, k)
                _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
                return _wrapped
            setattr(torch, name, _mk_ewise(orig))
        elif name == "einsum":
            def _mk_einsum(orig_fn):
                def _wrapped(*a, **k):
                    return _guard_einsum(orig_fn, a, k)
                _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
                return _wrapped
            setattr(torch, name, _mk_einsum(orig))
        elif name in ("matmul", "mm", "bmm"):
            def _mk_gemm(orig_fn):
                def _wrapped(*a, **k):
                    return _guard_matmul(orig_fn, name, a, k)
                _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
                return _wrapped
            setattr(torch, name, _mk_gemm(orig))

    # F.linear —— nn.Linear 前向主力，覆盖 lm_head / hc_head / MTP e_proj/h_proj
    try:
        import torch.nn.functional as _F
        final = getattr(_F, "linear", None)
        if final is not None and not getattr(final, "_mock_std_npu_wrapped", False):
            def _wlinear(*a, **k):
                return _guard_linear(final, a, k)
            _wlinear._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
            _F.linear = _wlinear
    except Exception:  # noqa: BLE001
        pass

    # 一元逐元素（模块级 torch.cos(t) 等）
    for name in _UNARY_OPS:
        orig = getattr(torch, name, None)
        if orig is None or getattr(orig, "_mock_std_npu_wrapped", False):
            continue

        def _mk_unary(orig_fn):
            def _wrapped(*a, **k):
                if not a:
                    return orig_fn(*a, **k)
                return _guard_unary(orig_fn, name, a[0], a[1:], k)
            _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch, name, _mk_unary(orig))

    for name in _METHODS:
        orig = getattr(torch.Tensor, name, None)
        if orig is None or getattr(orig, "_mock_std_npu_wrapped", False):
            continue

        def _mk_meth(orig_fn):
            def _wrapped(self, *a, **k):
                if name in ("add", "mul"):
                    return _guard_ewise(orig_fn, name, (self,) + a, k)
                return _guard_matmul(orig_fn, name, (self,) + a, k)
            _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch.Tensor, name, _mk_meth(orig))

    # ★#512：dunder 运算符（`@` `+` `-` `*` `/` 及反射/就地变体）。
    #   判定与同名显式方法一致（_has_npu_semantic_arg），输入不带 NPU 语义时
    #   原样放行（引擎侧 CPU 纯张量运算不受影响），仅多一层薄 Python 帧。
    for dname, dsem in _DUNDERS:
        orig = getattr(torch.Tensor, dname, None)
        if orig is None or getattr(orig, "_mock_std_npu_wrapped", False):
            continue

        def _mk_dunder(orig_fn, sem):
            def _wrapped(self, *a, **k):
                if sem == "ewise":
                    return _guard_ewise(orig_fn, dname, (self,) + a, k)
                return _guard_matmul(orig_fn, dname, (self,) + a, k)
            _wrapped.__name__ = dname
            _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch.Tensor, dname, _mk_dunder(orig, dsem))

    # 一元逐元素（Tensor 方法 t.cos() 等）
    for name in _UNARY_OPS:
        orig = getattr(torch.Tensor, name, None)
        if orig is None or getattr(orig, "_mock_std_npu_wrapped", False):
            continue

        def _mk_meth_unary(orig_fn):
            def _wrapped(self, *a, **k):
                return _guard_unary(orig_fn, name, self, a, k)
            _wrapped._mock_std_npu_wrapped = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch.Tensor, name, _mk_meth_unary(orig))

    _installed = True
    return True


def is_installed() -> bool:
    return _installed
