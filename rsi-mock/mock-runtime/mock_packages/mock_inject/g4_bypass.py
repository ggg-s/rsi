"""G4：P/D 阶段的四类旁路（B2 / B10 / B11 / B13）。

依据 doc 37 §6 G4 + 主代理**亲验真源码**（2026-09-18）。所有旁路都遵守
C13 决议（路径一致 + 执行次数一致）与方案 B 硬边界（只改"伸向硬件的手"）。

| 旁路 | 真源码锚点 | 为何必须旁路 | 做法 |
|---|---|---|---|
| **B2** `Datastore` | `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/` 下的 `local.hstore` 后端 | 真 hstore 是 **DPU/智能网卡卸载** 的 KV 存储层（`local.hstore` 是网络卸载路径）⟹ mock 无此硬件 | MagicMock 替身（`setup`/`close` 返 0；`put/get` no-op） |
| **B10** `buddy_allocator` | `vllm_ascend` 内引用 | 真 buddy allocator 走 CANN 的 **device 侧内存池**（`aclrtMallocAlign32` 等）⟹ mock 下是 host 内存 | 纯 Python buddy 分配器（同接口，返 host 地址） |
| **B11** `npu_ipc_engine` | `distributed/weight_transfer/npu_ipc_engine.py:66` | `get_ip()` 内 `s.connect(("8.8.8.8", 80))` —— **真的会发 UDP 路由探测**（无外网时**阻塞/超时**，最坏 300s）；且 `requests.post(url, timeout=300)` 会真连权重服务 | ① 预填 `get_ip()` 的 `lru_cache`（**不进真函数体**）② `_do_send` 的 http 分支短路 |
| **B13** `batch_invariant` | `vllm/model_executor/layers/batch_invariant.py:886` `enable_batch_invariant_mode()` | 该函数按 `current_platform` 选后端并**注册 aten 覆写**；mock 下 platform 是 vllm 默认（CPU），注册的覆写会**劫持** mock 的 aten 调用链 | 记录调用 + 不注册覆写（保"被调用"的执行次数一致） |

**★共同设计原则（对齐 feedback `mock_910b_hardware_not_software_behavior`）**：
旁路的是**硬件触达动作**（DPU 存储 / device 内存池 / 外网探测 / aten 覆写注册），
**不是** vllm 业务逻辑；且**保留被调用的事实**（不跳过调用点，只让调用变无害）。
"""

from __future__ import annotations

from types import ModuleType
import sys
from typing import Any
from unittest.mock import MagicMock

__all__ = [
    "install_hstore_bypass",
    "install_buddy_allocator",
    "install_npu_ipc_bypass",
    "install_batch_invariant_bypass",
    "install",
]


# ============================================================
# B2: local.hstore.Datastore 旁路
# ============================================================

def make_fake_datastore_module() -> ModuleType:
    """造 ``local.hstore`` 替身模块（真包是 DPU 卸载存储层）。"""
    mod = ModuleType("local.hstore")
    mod.__file__ = None  # type: ignore[assignment]
    mod.__path__ = []    # type: ignore[attr-defined]

    class Datastore:
        """真：DPU/智能网卡卸载的 KV 存储；mock：纯 no-op 记账。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._setup = False
            self._ops: list[str] = []

        def setup(self, *args: Any, **kwargs: Any) -> int:
            self._setup = True
            self._ops.append("setup")
            return 0

        def close(self) -> int:
            self._setup = False
            self._ops.append("close")
            return 0

        def put(self, *args: Any, **kwargs: Any) -> int:
            self._ops.append("put")
            return 0

        def get(self, *args: Any, **kwargs: Any) -> int:
            self._ops.append("get")
            return 0

        def exists(self, *args: Any, **kwargs: Any) -> int:
            self._ops.append("exists")
            return 0

        def remove(self, *args: Any, **kwargs: Any) -> int:
            self._ops.append("remove")
            return 0

        def __getattr__(self, name: str):
            if name.startswith("_"):
                raise AttributeError(name)
            return MagicMock(name=f"local.hstore.Datastore.{name}")

    mod.Datastore = Datastore  # type: ignore[attr-defined]
    return mod


def make_fake_hstore_parent_module() -> ModuleType:
    """造父包 ``local`` 替身。

    ★为什么必须（亲测踩坑，2026-09-18）：只把 ``local.hstore`` 塞进 ``sys.modules``
    不够——`import local.hstore` 时 CPython **先 import 父包 ``local``**，
    父包缺失则报 ``ModuleNotFoundError: No module named 'local'``
    （即使 `local.hstore` 已在 sys.modules 里）。
    """
    mod = ModuleType("local")
    mod.__file__ = None  # type: ignore[assignment]
    mod.__path__ = []    # type: ignore[attr-defined]   # 标记为包，允许 `local.hstore`
    return mod


def install_hstore_bypass() -> None:
    """B2：遮蔽 ``local.hstore``（真包是 DPU 卸载层，mock 无此硬件）。"""
    if "local.hstore" in sys.modules:
        return
    if "local" not in sys.modules:
        sys.modules["local"] = make_fake_hstore_parent_module()
    hstore = make_fake_datastore_module()
    sys.modules["local.hstore"] = hstore
    # 同时挂到父包属性上（`from local import hstore` 也能过）
    setattr(sys.modules["local"], "hstore", hstore)


# ============================================================
# B10: buddy_allocator 旁路
# ============================================================

class BuddyAllocator:
    """B10：纯 host 侧 buddy 分配器（真实现走 CANN device 内存池）。

    语义：把一大块 host 内存按 2 的幂切分，`allocate(size)` 返**非负 host 地址**
    （与真 device 地址形态一致：非负 int）。**不真分配** —— 用地址区间记账，
    避免 mock 跑大模型时真吃掉 host RAM（对齐 C10「显存是纯逻辑记账值」：
    这里是"device 内存池是纯逻辑记账值"）。

    ★为什么保留"地址非负 + 不重叠 + 可 free"三个语义：
    真源码拿返回地址直接写 KV/权重 ⟹ mock 下若返 0 或重叠地址，
    上层的"地址合法性检查"会误判失败；不重叠则便于调试定位。
    """

    # 2 的幂档位（真 buddy 也是 2 的幂），最小 4KB
    _MIN_SHIFT = 12

    def __init__(self, total_size: int, alignment: int = 4096) -> None:
        self.total_size = int(total_size)
        self.alignment = int(alignment)
        self._next = 0x1000_0000          # 起始假地址（避免与真 host 指针混淆）
        self._free: list[tuple[int, int]] = []   # (addr, size)

    def allocate(self, size: int) -> int:
        """分配（返回非负假地址；**不做真分配**）。"""
        need = self._round_up(int(size))
        addr = self._next
        self._next += need
        self._free.append((addr, need))
        return addr

    def free(self, addr: int) -> None:
        """释放（从记账表移除；`addr` 不存在时静默——对齐真实现的容错）。"""
        self._free = [(a, s) for (a, s) in self._free
                      if not (a == int(addr))]

    def deallocate(self, addr: int) -> None:
        """别名（真实现两种命名都有）。"""
        self.free(addr)

    def reset(self) -> None:
        self._next = 0x1000_0000
        self._free.clear()

    def allocated_bytes(self) -> int:
        return sum(s for _, s in self._free)

    def _round_up(self, size: int) -> int:
        unit = 1 << self._MIN_SHIFT
        if size <= unit:
            return unit
        # 向上取到 2 的幂
        shift = (size - 1).bit_length()
        return 1 << shift


def _ensure_parent_packages(mod_name: str) -> None:
    """确保 ``mod_name`` 的各级父包都在 sys.modules（否则 import 报父包缺失）。

    ★亲测（2026-09-18）：`local.hstore` 只塞子模块 → 报
    ``ModuleNotFoundError: No module named 'local'``；父包（含中间层）必须齐备，
    且父包要设 `__path__`（否则被当普通模块，`import a.b` 失败）。

    ★★真包优先（2026-09-20 阶段 7 容器内实测修正）：
    原实现用 ``if parent not in sys.modules`` 判据 —— 判据**太弱**：
    `vllm_ascend.device_allocator` 这时**还没被 import**（不在 sys.modules），
    于是这里塞了个 ``__path__ = []`` 的**空壳包**，
    随后 `worker/worker.py:61` 的
    ``from vllm_ascend.device_allocator.camem import CaMemAllocator``
    就再也找不到真文件 ⟹ ``ModuleNotFoundError``。
    **本机无 vllm-ascend 真包**（`vllm_ascend_src/` 不在 sys.path 的常态下），
    真子模块永不 import ⟹ 空壳无害 ⟹ 缺陷只在容器内暴露。

    ⟹ 改为：**先尝试导入真包**，只有真包确实不可得时才建壳（同 `defect③` 策略）。
    """
    import importlib

    parts = mod_name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            try:
                importlib.import_module(parent)  # ★真包优先
            except Exception:
                p = ModuleType(parent)
                p.__file__ = None  # type: ignore[assignment]
                p.__path__ = []    # type: ignore[attr-defined]
                sys.modules[parent] = p
        # 把子模块挂到父包属性上
        child = ".".join(parts[:i + 1])
        if child in sys.modules:
            setattr(sys.modules[parent], parts[i], sys.modules[child])


def install_buddy_allocator() -> None:
    """B10：把 ``BuddyAllocator`` 暴露到 `vllm_ascend` 可能 import 的位置。

    真路径（待阶段 4 接入时确认精确模块）；此处先注册两个**常见候选名**，
    均以**已存在的真模块为准**（不覆盖真实现，只在缺失时补）。
    """
    for mod_name in ("vllm_ascend.utils.buddy_allocator",
                     "vllm_ascend.device_allocator.buddy"):
        if mod_name in sys.modules:
            sys.modules[mod_name].BuddyAllocator = BuddyAllocator  # type: ignore[union-attr]
            _ensure_parent_packages(mod_name)
            continue
        _ensure_parent_packages(mod_name)
        mod = ModuleType(mod_name)
        mod.__file__ = None  # type: ignore[assignment]
        mod.BuddyAllocator = BuddyAllocator  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod
        _ensure_parent_packages(mod_name)


# ============================================================
# B11: npu_ipc_engine 旁路（★防真连 8.8.8.8:80）
# ============================================================

def install_npu_ipc_bypass() -> None:
    """B11：短路 ``get_ip()`` 的真外连 + `_do_send` 的真 HTTP。

    ★两条都亲验过（`npu_ipc_engine.py:63-70` 与 `:397-404`）：

    1. `get_ip()` 内 ``s.connect(("8.8.8.8", 80))`` —— 无外网时 UDP connect
       实际不发包（connect 只设默认目的地），但 **`getsockname()` 依赖路由表**；
       在无默认路由的容器里会抛异常 → 落到 ``socket.gethostbyname`` 分支
       → 可能报 ``gaierror`` ⟹ **必须预填 lru_cache**（不进真函数体）。
    2. `_do_send(send_mode="http")` → ``requests.post(url, timeout=300)``
       —— 无权重服务时**阻塞 300s** ⟹ 必须短路。

    ★做法：**预填 lru_cache** 而非替换函数——这样"函数被调用过"的事实仍在
    （`get_ip.cache_info()` 可见命中），符合 G4"保留调用事实"的原则。
    """
    try:
        from vllm_ascend.distributed.weight_transfer import npu_ipc_engine as _eng
    except (ImportError, ModuleNotFoundError):
        # vllm_ascend 未装（mock_bootstrap 裸环境）：正常跳过
        return
    except Exception as exc:  # noqa: BLE001
        # ★A5 修正（2026-09-18 对抗审查）：**非 ImportError 的异常不能静默吞**
        # —— 那会把"真模块 import 出错"伪装成"环境没装"，让 B11 在最需要时
        # 失效而无任何迹象。记一条显式告警供上层/测试发现。
        _IMPORT_FAILURES.append(("npu_ipc_engine", repr(exc)))
        return

    # --- ① 短路 get_ip（★替换函数体，不预填缓存）---
    #
    # ★亲测修正（2026-09-18）：**"预填 lru_cache"的做法是错的**。真源码
    # `get_ip()` **无参数**调用，而 lru_cache 的 key 是**实参元组** ——
    # `get_ip("__mock__")` 缓存在 key `("__mock__",)` 下，真调用 `get_ip()`
    # 走 key `()` ⟹ **miss → 真函数体照跑**（实测：`currsize=0` + 真函数体打印）。
    # 唯一可靠做法 = **替换函数本身**（并保留"被调用"的事实：包装里记账）。
    _NPU_IPC_GETIP_CALLS.clear()
    if not getattr(_eng.get_ip, "_mock_bypassed", False):
        _orig_get_ip = _eng.get_ip

        def _bypassed_get_ip(*args, **kwargs):
            _NPU_IPC_GETIP_CALLS.append(1)
            return _MOCK_HOST_IP

        _bypassed_get_ip._mock_bypassed = True  # type: ignore[attr-defined]
        _bypassed_get_ip._mock_orig = _orig_get_ip  # type: ignore[attr-defined]
        _eng.get_ip = _bypassed_get_ip

    # 同步模块内其它引用点（若有 `from .npu_ipc_engine import get_ip` 的调用方，
    # 它们持有的是旧对象；此处只能覆盖模块属性 + 已在本模块内的引用）
    for _attr in ("_get_ip_cached",):
        if hasattr(_eng, _attr):
            setattr(_eng, _attr, _eng.get_ip)

    # --- ② 短路 _do_send 的 http 分支 ---
    #
    # ★★幂等守卫修正（2026-09-18 亲验复现，验证代理发现）：
    # 标志必须打在 **`__dict__` 里存的那个 staticmethod 对象**上。
    # 原写法 `_bypassed_do_send._mock_bypassed = True`（下面）打的是
    # **装饰后的 staticmethod**，而 `Eng._do_send` 经描述符协议解析到
    # **内层函数**（无此属性）⟹ 守卫恒为 False ⟹ 每次 install 都重包装，
    # 与 `install()` docstring 的"幂等"声明矛盾（实测第二次 install 后
    # `_do_send` 是不同对象）。对照：`get_ip` 是模块上的普通函数，
    # 属性直读 ⟹ 其守卫本来有效。
    # ★★宿主类版本适配（2026-10-10，v0.30 适配）：
    #   - v0.23：`_do_send` 定义在 **`NPUIPCWeightTransferEngine`**（主类，
    #     `npu_ipc_engine.py:368`）。
    #   - v0.30：整文件重构 —— `_do_send` 移到 **`NPUIPCTrainerWeightTransferEngine`**
    #     （`:406`），主类**不再持有**该属性。旧写法硬取主类 ⟹
    #     `AttributeError: type object 'NPUIPCWeightTransferEngine' has no attribute '_do_send'`
    #     ⟹ `mock_bootstrap.install()` 直接崩、mock 在 v0.30 完全不可用（实测）。
    #   修法：**按候选类名逐个探测**（主类优先，再 Trainer 类），找到即包装；
    #   **两版都找不到则优雅跳过**（记一条 import-failure，不崩）——
    #   保持"mock 不因上游改名/搬家而整体失效"的容错原则。
    _do_send_holder = None
    for _cname in ("NPUIPCWeightTransferEngine",
                   "NPUIPCTrainerWeightTransferEngine"):
        _cls = getattr(_eng, _cname, None)
        if _cls is not None and hasattr(_cls, "_do_send"):
            _existing = _cls.__dict__.get("_do_send")
            if getattr(_existing, "_mock_bypassed", False):
                return  # 已包装（幂等）
            _do_send_holder = _cls
            break
    if _do_send_holder is None:
        # 上游两个版本都没有 `_do_send`（未来再改名/移除）⟹ 记失败但不崩
        _IMPORT_FAILURES.append(
            ("npu_ipc_engine._do_send", "no class exposes _do_send")
        )
        return

    _orig_do_send = _do_send_holder._do_send

    @staticmethod
    def _bypassed_do_send(args, names, dtype_names, shapes, ipc_handles,
                          tensor_sizes=None, packed=False):
        """短路三种发送模式（`ray` / `http` / callable），记账后返回。

        ★三种都要短路（亲验 `npu_ipc_engine.py:390-404`）：
        - ``"ray"`` → ``ray.get([h.update_weights.remote(...)])``：需真 Ray 集群
        - ``"http"`` → ``requests.post(url, timeout=300)``：**无服务则阻塞 300s**
        - ``callable`` → 调用方传入的回调（可能是真网络发送）

        三种在 mock 下都无真实对端 ⟹ 统一记为"已发送"（保留执行次数事实）。
        """
        send_mode = getattr(args, "send_mode", None)
        _NPU_IPC_SEND_LOG.append({
            "mode": str(send_mode), "n_names": len(names), "packed": packed,
        })
        return None

    _bypassed_do_send._mock_bypassed = True  # type: ignore[attr-defined]
    _bypassed_do_send._mock_orig = _orig_do_send  # type: ignore[attr-defined]
    _do_send_holder._do_send = _bypassed_do_send


_NPU_IPC_SEND_LOG: list[dict[str, Any]] = []
_NPU_IPC_GETIP_CALLS: list[int] = []

# ★A5：旁路安装时的**非预期** import 失败记录（区别于"环境未装"的正常跳过）
_IMPORT_FAILURES: list[tuple[str, str]] = []

# 假的本机 IP（真值需 socket 探测；mock 用一个稳定不可路由的文档网段地址）
_MOCK_HOST_IP = "192.0.2.1"


def get_npu_ipc_send_log() -> list[dict[str, Any]]:
    """返回 B11 发送记账（测试读）。"""
    return list(_NPU_IPC_SEND_LOG)


def get_npu_ipc_getip_calls() -> int:
    """返回 B11 `get_ip()` 被调用次数（测试读：验证"保留被调用事实"）。"""
    return len(_NPU_IPC_GETIP_CALLS)


def get_import_failures() -> list[tuple[str, str]]:
    """返回旁路安装时的非预期 import 失败（★A5：供测试/上层发现静默失效）。"""
    return list(_IMPORT_FAILURES)


# ============================================================
# B13: batch_invariant 旁路
# ============================================================

_BATCH_INVARIANT_CALLS: list[str] = []


def install_batch_invariant_bypass() -> None:
    """B13：拦截 ``enable_batch_invariant_mode`` 的 aten 覆写注册。

    ★为什么必须（亲验 `batch_invariant.py:886-906`）：
    真函数体做两件事——
    ① 置 ``_batch_invariant_MODE = True``（模块全局，**可观察状态**）
    ② ``torch.library.Library("aten", "IMPL")`` + 一批 ``impl(...)``
       （★在 **CPU** key 上注册覆写）。mock 下若真注册 ②，会**劫持 mock 自己的
       aten 调用链**（阶段 3 刚在 `PrivateUse1` 注册了 `empty.memory_format` 等）。

    ★A6 修正（2026-09-18 对抗审查 CONFIRMED 方向，主代理核真源码后细化）：

    原实现"整体 no-op"**丢掉了 ①**，使 mock 下 `_batch_invariant_MODE` 恒为 False
    —— 与真机的**可观察状态不一致**（真机调用后为 True）。虽然真正决定算子选择的
    门控在**调用点**（`linear.py:223` ``envs.VLLM_BATCH_INVARIANT and
    current_platform.is_cuda_alike()``，mock 下 platform 非 CUDA-alike ⟹ 走非
    batch-invariant 分支，**与真机 mock 环境的行为一致**），但"启用标志"这一
    模块级可观察状态应当贴真。

    ⟹ 修正为：**保留 ①（置标志）+ 记账 + 跳过 ②（不注册覆写）**。

    ★为何跳过 ② 不违反"代码路径一致"：② 的效果是**改 torch 全局算子语义**，
    属数值层（主人明确"不关心效果/算子精度不验"）；其**控制流影响**（算子选择）
    由调用点门控决定，mock 下两个分支都会走"非 CUDA-alike"路径 ⟹ 控制流不受影响。
    ★B13 模块路径**按上游版本线追加**（2026-10-10，v0.30 适配；只追加不改旧）：
      - v0.23：`vllm.model_executor.layers.batch_invariant`
      - **v0.30：`vllm.model_executor.determinism.batch_invariant`**
        （上游把它从 `layers/` 搬到 `determinism/`）
    """
    for mod_name in ("vllm.model_executor.layers.batch_invariant",          # v0.23
                     "vllm.model_executor.determinism.batch_invariant"):    # v0.30
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        fn = getattr(mod, "enable_batch_invariant_mode", None)
        if fn is None or getattr(fn, "_mock_bypassed", False):
            continue

        _orig = fn

        def _bypassed_enable(*args, _bound_mod=mod, **kwargs):
            _BATCH_INVARIANT_CALLS.append("enable")
            # ★保留真函数体的 ①：置模块级启用标志（可观察状态贴真）
            try:
                setattr(_bound_mod, "_batch_invariant_MODE", True)
            except Exception:  # noqa: BLE001
                pass
            # ② 有意跳过：不注册 aten 覆写（防劫持 mock 的 aten 链）
            return None

        _bypassed_enable._mock_bypassed = True   # type: ignore[attr-defined]
        _bypassed_enable._mock_orig = _orig      # type: ignore[attr-defined]
        mod.enable_batch_invariant_mode = _bypassed_enable
        break  # ★首个命中的模块即目标（同一次安装**只**绑一个真模块）


def get_batch_invariant_calls() -> list[str]:
    """返回 B13 调用记账（测试读）。"""
    return list(_BATCH_INVARIANT_CALLS)


# ============================================================
# 统一入口
# ============================================================

def install() -> None:
    """装全部四项旁路（幂等；顺序无关——彼此不改同一符号）。"""
    install_hstore_bypass()
    install_buddy_allocator()
    install_npu_ipc_bypass()
    install_batch_invariant_bypass()