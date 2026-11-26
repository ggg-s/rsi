"""档1 KV 半记账 工厂惰性判据回归门（任务 #507/#509，docs/50-65）。

**本测试钉死的两类崩点（均"只有容器 E2E 真跑才暴露"）**：

1. **late-binding 闭包 bug**：`_patch_tensor_factory` 的 `_make(orig_fn)` 闭包
   捕获循环变量 `name`，循环结束后 `name == "full_like"` ⟹ 所有工厂包装共享
   终值 ⟹ `"full_like" in ("zeros","zeros_like")` 恒 False ⟹ 容器 worker 里
   KV 大张量**从不 lazy**（RSS 32GiB 实心）。修法 = `_make(orig_fn, fname)`
   用默认参数绑定（见 npu_backend.py:564 `def _make(orig_fn, fname)`）。

2. **flat-numel 判据 TypeError**：真源码 KV 分配
   (`vllm_ascend/worker/model_runner_v1.py:_allocate_int8_cache_tensor`)
   用**扁平整数**调 `torch.zeros(numel_int, dtype=..., device=...)`（不是形状
   元组）。而 `_kv_lazy_is_large` / `_observe_big_zeros` 里 `size = tuple(int)`
   抛 `TypeError` 被 `except: return False` 吞掉 ⟹ KV 既不 lazy 也不产生
   观察行（OBS 对 offload CPU 池的**元组**形态能记、对 KV 的**扁平**形态全静默）
   —— 修复前容器 `kv_lazy_hits=0` / KV 无任何 OBS 行的直接根因。

**判据语义（对齐 mock 语义上下文）**：`device="npu"`（原字面）工厂大 zeros
= 真机 NPU KV 张量 ⟹ lazy（torch.empty，物理按写分配）+ 登记 NPU 语义
（std_op_npu_guard，防针对 KV 的裸 torch 大算子 CPU 真算）。普通 CPU 大 zeros
（offload CPU 池 `torch.zeros((127532,32768),device=cpu)`×22）**同样 lazy**
（`MOCK_KV_LAZY_CPU=1` 默认开）——依据主人 2026-10-26 原则：mock 下这类池
**数据为空 + 不校验 CPU/内存真执行** ⟹ 忽略其一致性直接压缩内存。
"""
import os
import subprocess
import sys
import textwrap

import pytest

import torch
from mock_torch_npu import npu_backend as nb

_MP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------- 判据单元


def test_is_large_flat_numel_large(monkeypatch: pytest.MonkeyPatch):
    """回归#2：扁平 numel（真源码 KV 形态）≥ 阈值 ⟹ True（修复前 TypeError→False）。"""
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    assert nb._kv_lazy_is_large("zeros", (194886144,), {"dtype": "int8"}) is True


def test_is_large_shape_tuple_large(monkeypatch: pytest.MonkeyPatch):
    """形状元组＝128MiB（恰阈值）⟹ True。"""
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    assert nb._kv_lazy_is_large("zeros", ((8192, 4096),), {"dtype": "float32"}) is True


def test_is_large_small_flat_int(monkeypatch: pytest.MonkeyPatch):
    """小扁平 numel ⟹ False（不 lazy，保真优先）。"""
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    assert nb._kv_lazy_is_large("zeros", (1024,), {"dtype": "int8"}) is False


def test_is_large_zeros_like_ref(monkeypatch: pytest.MonkeyPatch):
    """zeros_like 按 ref.shape 判；大 ⟹ True、小 ⟹ False。"""
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    import torch
    big = torch.empty(194886144, dtype=torch.int8)
    small = torch.empty(4, dtype=torch.int8)
    assert nb._kv_lazy_is_large("zeros_like", (big,), {}) is True
    assert nb._kv_lazy_is_large("zeros_like", (small,), {}) is False


def test_is_large_arg_kwarg_size_equivalent(monkeypatch: pytest.MonkeyPatch):
    """positional vs kwargs.size 等价。"""
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    a = nb._kv_lazy_is_large("zeros", (194886144,), {"dtype": "int8"})
    b = nb._kv_lazy_is_large("zeros", (), {"size": (194886144,), "dtype": "int8"})
    assert a is b is True


# ------------------------------------------------- varargs 多位置参数（#567）


def test_is_large_varargs_multi_positional(monkeypatch: pytest.MonkeyPatch):
    """★#567：`torch.zeros(256, 262144)` 是**多个位置参数**，必须按完整 shape 判。

    修复前 `size = args[0]` 只取第一维 256 ⟹ 256×4B=1KB < 128MiB ⟹ 误判"非大张量"
    ⟹ 不 lazy ⟹ 真清零占满物理。真源码触发点 = vllm `patch_uva.py:132
    UvaBufferWrapper.__init__` 的 `torch.zeros(size, dtype=..., device="cpu",
    pin_memory=True)`（`[max_num_seqs, max_model_len]` 索引表，P 侧 256×262144）。
    """
    monkeypatch.delenv("MOCK_KV_LAZY_MIN_BYTES", raising=False)
    # P 侧 UVA 索引表真实形态：两个位置参数
    assert nb._kv_lazy_is_large(
        "zeros", (256, 262144), {"dtype": "int32", "device": "cpu"}) is True
    # 三个位置参数同样合并（256×1024×1024×4B = 1 GiB > 阈值）
    assert nb._kv_lazy_is_large(
        "zeros", (256, 1024, 1024), {"dtype": "float32"}) is True
    # 小 varargs 仍不 lazy（保真）
    assert nb._kv_lazy_is_large("zeros", (4, 8), {"dtype": "float32"}) is False


def test_shape_from_factory_args_forms():
    """`_shape_from_factory_args` 归一四种合法形态（与 torch 语义一致）。"""
    assert nb._shape_from_factory_args((256, 262144), {}) == (256, 262144)
    assert nb._shape_from_factory_args(((256, 262144),), {}) == (256, 262144)
    assert nb._shape_from_factory_args((67108864,), {}) == (67108864,)
    assert nb._shape_from_factory_args((), {"size": (256, 262144)}) == (256, 262144)
    assert nb._shape_from_factory_args((), {"size": 1024}) == (1024,)
    # 含 Tensor（zeros_like 的 ref）⟹ 不推导，交给上层按 ref.shape 处理
    import torch
    assert nb._shape_from_factory_args((torch.empty(4),), {}) is None
    assert nb._shape_from_factory_args((), {}) is None


def test_patched_factory_varargs_cpu_big_zero_lazies(tmp_path):
    """★#567 端到端：装配后 `torch.zeros(256, 262144, dtype=int32, device="cpu")`
    （UVA 索引表形态）命中 lazy，且 shape/dtype/device 全真。"""
    log = tmp_path / "lazy_varargs.log"
    code = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        t = torch.zeros(256, 262144, dtype=torch.int32, device="cpu")
        assert tuple(t.shape) == (256, 262144), t.shape
        assert t.dtype == torch.int32
        assert t.device.type == "cpu", t.device
        print("varargs_lazy_ok")
    """)
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvlazy",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "MOCK_KV_LAZY_LOG": str(log),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "varargs_lazy_ok" in proc.stdout
    lazy_lines = [
        ln for ln in log.read_text().splitlines()
        if ln.startswith("zeros|") and "shape=[256, 262144]" in ln
    ]
    assert lazy_lines, "varargs 大 zeros 未命中 lazy（#567 修复未生效）"


# ---------------------------------------------------------------- 观察/日志


def test_observe_big_zeros_flat_numel_writes_line(tmp_path, monkeypatch):
    """回归#2：扁平 numel 不崩且写出完整行（was_npu/device/lazy/shape）。"""
    log = tmp_path / "obs.log"
    monkeypatch.setenv("MOCK_KV_LAZY_LOG", str(log))
    nb._observe_big_zeros(
        "zeros", (194886144,),
        {"dtype": "int8", "device": "npu"},
        was_npu=True, lazy=True,
    )
    lines = log.read_text().splitlines()
    assert lines, "扁平 numel OBS 未写出任何行（修复前 TypeError 静默吞掉）"
    assert "OBS|" in lines[0] and "zeros" in lines[0]
    assert "was_npu=True|lazy=True|device=npu|shape=[194886144]|dtype=int8" in lines[0], lines[0]


def test_observe_big_zeros_env_gate_off(tmp_path, monkeypatch):
    """env 未设 ⟹ 不写不建文件。"""
    monkeypatch.delenv("MOCK_KV_LAZY_LOG", raising=False)
    import torch
    nb._observe_big_zeros("zeros", (194886144,), {"dtype": torch.int8}, True, True)
    assert not list(tmp_path.glob("*.log"))


def test_kv_lazy_log_flat_numel_shape(tmp_path, monkeypatch):
    """lazy 命中日志：扁平 numel 显示 [numel] 不崩。"""
    log = tmp_path / "lazy.log"
    monkeypatch.setenv("MOCK_KV_LAZY_LOG", str(log))
    nb._kv_lazy_log("zeros", (194886144,), {"dtype": "int8", "device": "npu"}, 194886144)
    content = log.read_text().strip()
    assert "nbytes=194886144|shape=[194886144]|dtype=int8" in content


# --------------------------------------------------------------- CPU lazy（#513）


def test_cpu_lazy_enabled_default_true(monkeypatch: pytest.MonkeyPatch):
    """MOCK_KV_LAZY_CPU 默认 1（主人 2026-10-26 原则：CPU 大 zeros 也压缩）。"""
    monkeypatch.delenv("MOCK_KV_LAZY_CPU", raising=False)
    assert nb._kv_lazy_cpu_enabled() is True
    monkeypatch.setenv("MOCK_KV_LAZY_CPU", "0")
    assert nb._kv_lazy_cpu_enabled() is False


def test_factory_device_is_cpu_forms(monkeypatch: pytest.MonkeyPatch):
    """cpu 判据覆盖：缺省/str 'cpu'/'cpu:0'/torch.device('cpu')/None；非 cpu 拒绝。"""
    assert nb._factory_device_is_cpu({}) is True
    assert nb._factory_device_is_cpu({"device": "cpu"}) is True
    assert nb._factory_device_is_cpu({"device": "cpu:0"}) is True
    assert nb._factory_device_is_cpu({"device": None}) is True
    import torch
    assert nb._factory_device_is_cpu({"device": torch.device("cpu")}) is True
    assert nb._factory_device_is_cpu({"device": "npu:0"}) is False
    assert nb._factory_device_is_cpu({"device": torch.device("meta")}) is False


def test_observe_big_zeros_cpu_pool_lazy_flag(tmp_path, monkeypatch):
    """offload CPU 池形态：OBS 行 lazy=True（修复前 CPU 池恒 lazy=False）。"""
    log = tmp_path / "obs_cpu.log"
    monkeypatch.setenv("MOCK_KV_LAZY_LOG", str(log))
    nb._observe_big_zeros(
        "zeros", ((127532, 32768),),
        {"dtype": "int8", "device": "cpu"},
        was_npu=False, lazy=True,
    )
    lines = log.read_text().splitlines()
    assert "OBS|zeros|" in lines[0]
    assert "was_npu=False|lazy=True|device=cpu|shape=[127532, 32768]" in lines[0], lines[0]


def test_patched_factory_cpu_big_zero_lazies(tmp_path):
    """实际装配后 `torch.zeros((127532,32768),device='cpu')`（offload 池形态）lazy。
    shape/dtype/device 一致；物理 = torch.empty（RSS 不立即占）。"""
    log = tmp_path / "lazy_cpu_e2e.log"
    code = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        t = torch.zeros((127532, 32768), dtype=torch.int8, device="cpu")
        assert tuple(t.shape) == (127532, 32768), t.shape
        assert t.dtype == torch.int8
        assert t.device.type == "cpu", t.device
        # lazy=empty：与 zeros 的可见差别是内容未清零（写后一致，读未写为任意值）。
        # 判据承重 = lazy 日志命中（见下）+ shape/dtype/device 不变。
        print("cpu_lazy_ok")
    """)
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvlazy",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "MOCK_KV_LAZY_LOG": str(log),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cpu_lazy_ok" in proc.stdout
    lazy_lines = [
        ln for ln in log.read_text().splitlines()
        if ln.startswith("zeros|") and "shape=[127532, 32768]" in ln
    ]
    assert lazy_lines, "CPU 大 zeros 未命中 lazy（_kv_lazy_cpu_enabled/判据未生效）"


def test_patched_factory_cpu_small_zero_not_lazy(tmp_path):
    """小 CPU zeros（<阈值）不 lazy——保真优先，避免误伤小分配。"""
    log = tmp_path / "lazy_cpu_small.log"
    code = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        t = torch.zeros((4, 4), dtype=torch.float32, device="cpu")
        t.fill_(1.0)
        assert float(t[0, 0]) == 1.0  # 真 zeros 写入后读 1.0（lazy=empty 未写行为不定）
        print("cpu_small_ok")
    """)
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvlazy",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "MOCK_KV_LAZY_LOG": str(log),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cpu_small_ok" in proc.stdout
    assert not log.exists() or "shape=[4, 4]" not in log.read_text(), "小 zeros 不应 lazy"


# --------------------------------------------------- 已装工厂端到端（子进程）


def test_patched_factory_flat_npu_zero_lazies(tmp_path):
    """回归#1+#2：实际装配后 `torch.zeros(flat, device="npu")` lazy 命中 + shape 一致。"""
    log = tmp_path / "lazy_e2e.log"
    code = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        assert getattr(torch.zeros, "_mock_npu_wrapped", False), "zeros 未包装"
        t = torch.zeros(194886144, dtype=torch.int8, device="npu")
        assert tuple(t.shape) == (194886144,), t.shape
        assert t.dtype == torch.int8
        assert t.device.type == "cpu", t.device  # mock resolve npu->cpu 物理
        print("flat_lazy_ok")
    """)
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvlazy",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "MOCK_KV_LAZY_LOG": str(log),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "flat_lazy_ok" in proc.stdout
    lazy_lines = [
        ln for ln in log.read_text().splitlines()
        if ln.startswith("zeros|") and "nbytes=194886144" in ln
    ]
    assert lazy_lines, "扁平 npu zero 未命中断层（late-binding/flat 修复未生效）"


# --------------------------------------------------- #514 统一缓冲区（单块共享）


def test_shared_block_unified_buffer_subprocess(tmp_path):
    """#514 主人方案「统一缓冲区」：KV 数据面所有大 zero 共享**一块** storage。

    判据（子进程，避免污染模块级 `_KV_SHARED_BLOCK`）：
      - 开 `MOCK_KV_SHARED_BYTES=1GiB`：两次 KV 大分配 share 同一基址、data_ptr 不同
        （每 KV 张量=共享块上一个带偏移视图），shape/dtype 全真（CV7 结构字段不受影响）；
      - 关（默认 0）：行为不变，逐块 lazy（独立 storage，基址不同）；
      - offload CPU 池（was_npu=False 大 bf16）**不**混入共享块（独立 storage）；
      - 单块超容量 ⇒ 回退逐块 lazy（不崩）。
    """
    log = tmp_path  # noqa: F841 - 占位（避免未用变量告警）

    shared_on = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        a = torch.zeros(692766208, dtype=torch.int8, device="npu")     # KV 主体扁平
        b = torch.zeros(1387954176, dtype=torch.int8, device="npu")    # 第二块 KV
        sa, sb = a.untyped_storage(), b.untyped_storage()
        assert sa.data_ptr() == sb.data_ptr(), "两 KV 张量存储基址应相同（统一缓冲）"
        assert a.data_ptr() != b.data_ptr(), "data_ptr 应各自不同（偏移）"
        assert tuple(a.shape) == (692766208,) and a.dtype == torch.int8
        assert tuple(b.shape) == (1387954176,) and b.dtype == torch.int8
        # offload CPU 池：was_npu=False ⟹ 不混入共享块
        off = torch.zeros((16384, 8192), dtype=torch.bfloat16, device="cpu")
        assert off.untyped_storage().data_ptr() != sa.data_ptr(), "offload 池不应进共享块"
        # 单块超容量：回退逐块 lazy（独立块，不崩）
        big = torch.zeros(1 << 36, dtype=torch.uint8, device="npu")    # 64GiB > 8GiB cap
        assert big.untyped_storage().data_ptr() != sa.data_ptr()
        print("shared_on_ok")
    """)

    shared_off = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        a = torch.zeros(692766208, dtype=torch.int8, device="npu")
        b = torch.zeros(692766208, dtype=torch.int8, device="npu")
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), \\
            "关闭共享块时逐块 lazy 应保持独立 storage"
        print("shared_off_ok")
    """)

    for name, code, extra_env, want in (
        ("shared_on", shared_on, {"MOCK_KV_SHARED_BYTES": str(1 << 33)}, "shared_on_ok"),  # 8GiB cap
        ("shared_off", shared_off, {"MOCK_KV_SHARED_BYTES": "0"}, "shared_off_ok"),
    ):
        env = {
            "MOCK_AUTOLOAD": "0",
            "PYTHONPATH": _MP,
            "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvshared",
            "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
            **extra_env,
        }
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env,
            timeout=180,
        )
        assert proc.returncode == 0, f"[{name}] stdout={proc.stdout} stderr={proc.stderr}"
        assert want in proc.stdout, f"[{name}] 缺判据 {want}"

    # 主进程内共享块纯函数（不装配工厂，无全局污染风险小）
    os.environ["MOCK_KV_SHARED_BYTES"] = str(1 << 30)
    try:
        x = nb._kv_shared_alloc("zeros", ((2048, 2048),), {"dtype": "float32"})
        assert tuple(x.shape) == (2048, 2048) and x.dtype == torch.float32
        assert nb._kv_shared_alloc("zeros", (), {"dtype": "uint8"}) is None
        assert nb._kv_shared_alloc("zeros", ((0,),), {"dtype": "uint8"}) is None
        assert nb._kv_shared_alloc("zeros", ((1 << 31),), {"dtype": "uint8"}) is None, "超容量应 None 兜底"
    finally:
        os.environ["MOCK_KV_SHARED_BYTES"] = "0"


def test_patched_factory_zeros_like_big_does_not_break(tmp_path):
    """C48-SMG 1:1 回归：#513 lazy 兜底对 `zeros_like` 不得拼 `torch.empty(tensor)`。

    **容器真跑暴露的确定性崩点**（2026-10-27 B4-01 重启 FAIL 根因）：
      `activation.py:41 npu_swiglu → npu_op_contracts.py:703 _zeros_like(a)
       → torch.zeros_like(t)` 命中 lazy（超大 profile 形状达 kv_big 阈值），
      兜底却执行 `torch.empty(*args)` ⟹ `args[0]` 是 Tensor ⟹
      `TypeError: empty(): argument 'size' (position 1) must be tuple of ints`。
      普通档 profile 形状小未达阈值，故此前默认轮不崩——只有 C48-SMG 1:1 超大形状走出。

    **判据**：装配工厂后（MOCK_KV_SHARED_BYTES=0 聚焦逐块 lazy 兜底）：
      (a) `torch.zeros_like(大 ref)`（无 device ⟹ was_npu=False）不崩、
          shape/dtype 与 ref 一致、lazy 日志命中；
      (b) `torch.zeros_like(ref, device="npu")`（KV 显式形态）同样不崩。
    """
    log = tmp_path / "lazy_zeros_like.log"
    code = textwrap.dedent("""
        import torch
        from mock_torch_npu import npu_backend as nb
        nb._patch_tensor_factory()
        assert getattr(torch.zeros_like, "_mock_npu_wrapped", False), "zeros_like 未包装"
        ref = torch.empty(194886144, dtype=torch.int8)   # 186MiB > 128MiB 阈值
        z = torch.zeros_like(ref)                        # 无 device ⟹ was_npu=False ⟹ cpu lazy
        assert tuple(z.shape) == (194886144,) and z.dtype == torch.int8, (z.shape, z.dtype)
        zn = torch.zeros_like(ref, device="npu")         # KV 显式形态（was_npu=True）也不崩
        assert tuple(zn.shape) == (194886144,) and zn.dtype == torch.int8
        print("zeros_like_ok")
    """)
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_kvlazy",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "MOCK_KV_LAZY_LOG": str(log),
        "MOCK_KV_SHARED_BYTES": "0",   # 关共享块：聚焦逐块 lazy 兜底路径
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "zeros_like_ok" in proc.stdout
    lazy_lines = [
        ln for ln in log.read_text().splitlines()
        if ln.startswith("zeros_like|") and "nbytes=194886144" in ln
    ]
    assert lazy_lines, "zeros_like 大对象未命中 lazy（修复后应经 empty_like 兜底）"
