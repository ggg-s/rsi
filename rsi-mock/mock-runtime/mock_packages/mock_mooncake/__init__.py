"""mock_mooncake: KV 传输遮蔽（阶段 3 实装 F1/F2/F3）。

**真实链**（doc 37 §6 头注，主代理亲验）：

```
ascend_transport.so → adxl::AdxlEngine → libcann_hixl.so + libhcomm.so → 910B 片上网口 200G
```

**无 libhccl、无 libibverbs**。mock 做**整包遮蔽 + 本地 IPC**。

**★遮蔽的三个硬约束（缺一即触真硬件）**：

1. **真包永不 import**：`import mooncake.engine` 本身会加载 `engine.so`
   → 触发 `ascend_transport.so` 的 `dlopen` 链。故必须在**任何 import 之前**
   把 mock 模块塞进 `sys.modules`。
2. **`__file__` 必须为 `None`**：否则 `assert mooncake.__file__ is None`
   （S3-2 判据）不成立；也说明真包被加载过。
3. **子模块必须齐备**：真源码的 import 形态有 **3 种**
   （`from mooncake.engine import TransferEngine` / `from mooncake.store import ...` /
   `import mooncake`），故 `mooncake` / `mooncake.engine` / `mooncake.store`
   **三个** ModuleType 都要注册。

**★注册时机（关键，亲验 `mock_bootstrap.py` 步 2.5）**：
本 `install()` 由 `mock_bootstrap.install()` 在 **`import vllm_ascend` 之前**调用
（步 2.5），此时真 mooncake 尚未被任何模块 import ⟹ 遮蔽有效。
"""

from __future__ import annotations

import sys
from types import ModuleType

from . import contract, fake_engine
from .engine import TransferEngine, TransferEngineConfig
from .fake_engine import MockTransferEngine, get_transfer_engine, reset_transfer_engines
from .store import MooncakeDistributedStore, ReplicateConfig

_INSTALLED = False

__all__ = [
    "install", "uninstall", "is_installed",
    "MockTransferEngine", "get_transfer_engine", "reset_transfer_engines",
    "TransferEngine", "TransferEngineConfig",
    "MooncakeDistributedStore", "ReplicateConfig",
    "contract", "fake_engine",
]


def _make_module(name: str, **attrs) -> ModuleType:
    """造一个 ModuleType，`__file__` **不设**（默认 `None`）⟹ S3-2 判据成立。

    ★为什么显式删掉 `__file__`：`ModuleType(name)` 构造时**本来**就没有
    `__file__` 属性（`getattr(mod, "__file__", None)` 已是 None）。但若有人
    误用 `importlib` 路径加载，`__file__` 会被设上 ⟹ 显式 pop 保证干净。
    """
    mod = ModuleType(name)
    mod.__file__ = None  # type: ignore[assignment]
    mod.__path__ = []    # type: ignore[attr-defined]  # 标记为包，防 "not a package" 报错
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _find_real_mooncake_dir() -> str | None:
    """查真实 mooncake 包目录（不含自身 mock 包）。

    从 ``sys.path`` 逐个找含 ``mooncake/__init__.py`` 的目录，跳过本仓库
    ``mock_packages``（那里若也有同名目录会自噬）。

    Returns:
        真实包目录路径；找不到返回 ``None``（此时 real_engine 模式会退化成
        「engine 也 import 不到」，属配置错误，由调用方日志暴露）。
    """
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for entry in sys.path:
        if not entry:
            continue
        cand = os.path.join(entry, "mooncake")
        if os.path.abspath(cand) == os.path.join(here, "mooncake"):
            continue
        if os.path.isfile(os.path.join(cand, "__init__.py")):
            return cand
    return None


def install(real_engine: bool = False) -> None:
    """F1：遮蔽真 mooncake（幂等）。

    Args:
        real_engine: 为 True 时 **不遮蔽** ``mooncake.engine``（让真实
            ``engine.so`` 被加载，用于 C++ gcov 覆盖采集），而
            ``mooncake.store`` 与顶层 ``mooncake`` 仍走 mock。

            ★为什么需要这个分模块开关（2026-11-04 实测）：``ascend_store``
            的 backend 在 ``pool_worker.py:247`` 执行
            ``from mooncake.store import ReplicateConfig``，会 dlopen
            ``libmooncake_store.so`` —— 该库（**原版，md5 与备份一致**）
            引用 ``aclrtMemExportToShareableHandleV2``，而 fake libascendcl
            不导出该符号 ⟹ **必然 ImportError**，整个 Worker 起不来。
            而 KV 直传面走的是 ``mooncake.engine``，两者是**不同模块**。
            故只放开 engine、继续遮蔽 store。

    Note:
        默认 ``real_engine=False`` = 三个模块全遮蔽 = 原行为零变化。
    """
    global _INSTALLED
    if _INSTALLED:
        return

    # --- mooncake.engine ---
    #   real_engine=True 时不注册 ⟹ 后续 `from mooncake.engine import ...`
    #   经顶层包 __path__ 找到真实 engine.so（见下方顶层包构造）。
    engine = None
    if not real_engine:
        engine = _make_module(
            "mooncake.engine",
            TransferEngine=TransferEngine,
            TransferEngineConfig=TransferEngineConfig,
        )

    # --- mooncake.store ---
    store = _make_module(
        "mooncake.store",
        MooncakeDistributedStore=MooncakeDistributedStore,
        ReplicateConfig=ReplicateConfig,
    )

    # --- mooncake（顶层包）---
    if real_engine:
        # ★real_engine 模式：顶层包必须携带**真实包目录**作 __path__，
        #   否则 `from mooncake.engine import ...` 在空路径下 ModuleNotFound。
        #   （2026-11-04 实测：__path__=[] 时 engine 必然 import 失败。）
        #   真实包的 __init__.py 仅一行注释、无 import ⟹ 不会顺带拉起 store。
        real_dir = _find_real_mooncake_dir()
        mooncake = _make_module(
            "mooncake",
            store=store,
            __version__="0.0.0-mock",
        )
        if real_dir:
            mooncake.__path__ = [real_dir]          # type: ignore[attr-defined]
            mooncake.__file__ = real_dir + "/__init__.py"  # type: ignore[assignment]
        else:
            # 显式告警而非静默：否则后续 `import mooncake.engine` 会在
            # 空 __path__ 下 ModuleNotFound，报错点离根因很远。
            print(
                "[mock_mooncake] WARN: MOCK_MOONCAKE_REAL_ENGINE_ONLY=1 但未在 "
                "sys.path 找到真实 mooncake 包 ⟹ engine 将 import 失败。"
                "检查 PYTHONPATH 是否前置了 skb_install_asc。",
                file=sys.stderr,
            )
    else:
        mooncake = _make_module(
            "mooncake",
            engine=engine,
            store=store,
            __version__="0.0.0-mock",
        )

    sys.modules["mooncake"] = mooncake
    if engine is not None:
        sys.modules["mooncake.engine"] = engine
    sys.modules["mooncake.store"] = store

    # ★S3-2 断言：真包未被加载（若此处失败，说明 import 顺序错——真包已进 sys.modules）。
    #   real_engine=True 时跳过该断言：此时 sys.modules["mooncake"] 仍是本函数
    #   造的 ModuleType（__file__=None），但 `mooncake.engine` 会由真实包写入，
    #   属预期。
    if not real_engine:
        assert getattr(sys.modules.get("mooncake"), "__file__", None) is None, \
            "真 mooncake 被导入！检查 mock_bootstrap.install() 的调用时机（须早于 import vllm_ascend）"

    _INSTALLED = True


def uninstall() -> None:
    """撤下遮蔽（仅供测试；生产路径不需要）。"""
    global _INSTALLED
    for name in ("mooncake.engine", "mooncake.store", "mooncake"):
        sys.modules.pop(name, None)
    _INSTALLED = False


def is_installed() -> bool:
    return _INSTALLED