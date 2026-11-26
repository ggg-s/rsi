"""真部署「延迟补装」回归门 —— CV7 结构登记器不再静默失效（循环 D / 2026-10-21）。

## 背景（亲验根因，docs/50-48 §4.5）

`sitecustomize._install_kv_geom_probe()` 在**解释器启动时**（`vllm serve` import
vllm 前）执行；其 `_install_probe`/`_install_store_probe` 用**被动 `sys.modules`
探测**（本地无 vllm 时不能主动 import，否则拉重依赖报错）。此刻 kv_p2p / store
模块**必不在** `sys.modules` ⟹ 打印 `[struct] 未装` 并返回、`_REGISTERED` 恒
False、**永不重试** ⟹ **CV7 强校验在真部署（DSV4/GLM）全程静默不激活**（#426
D 日志 `[struct] 无已加载的 kv_p2p 模块 ⟹ 结构登记器未装` × 6；`/dev/shm/
mock_struct_decl_*` 计数 0）。进程内单测先 import 假模块再装 ⟹ 全绿，掩盖
真部署失效 —— "只有真跑才暴露"。

## 修复

`sitecustomize._arm_geom_deferred_install`：包装 `builtins.__import__`，kv_p2p /
store 模块**真正加载后**补调对应 `_install_probe` / `_install_store_probe`（两者
幂等），装完还原。

## 本测试

在**子进程**里加载真 `sitecustomize` + 真 `_struct_registrar` + 真延迟补装逻辑，
**先不注入**假 kv_p2p 模块（复刻真部署时序：sitecustomize 时点无候选）⟹ 断言
`_REGISTERED` 仍 False ⟹ **再注入**假模块（复刻引擎初始化时才 import）+ 触发一次
真实 import ⟹ 断言登记器**真的补装成功**（`_REGISTERED=True` + worker 被包装）⟹
注入 store 模块再触发 ⟹ `_STORE_REGISTERED` + `builtins.__import__` 还原。

**仓边界**：本文件住在**加严仓**（采集侧 = `hardening.struct_registrar`），
但被测对象是 **mock 仓的 `sitecustomize`**。两个仓都必须在 `sys.path` 上 ——
mock 仓的 `sitecustomize` 在 `MOCK_VALIDATE=1` 时通过
`import hardening.struct_registrar` 拉起采集侧（依赖方向 hardening → mock），
未装加严仓时该调用静默跳过。
"""

import os
import subprocess
import sys
import textwrap

from _paths import MOCK_PACKAGES as _MP  # noqa: E402

ROOT = str(_MP)                                  # mock 仓 mock_packages/
HARDENING_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)                                                # 加严仓根（本文件所在仓）


def _driver() -> str:
    return textwrap.dedent(r'''
        import builtins, importlib.util, os, sys, types
        sys.path.insert(0, <MP>)
        sys.path.insert(0, <MB>)
        # ★加载"我们的" sitecustomize.py（避开解释器启动时 `site` 模块已自动
        #   加载的系统桩 /usr/lib/python3.12/sitecustomize.py）
        _path = os.path.join(<MP>, "sitecustomize.py")
        _spec = importlib.util.spec_from_file_location("mock_sc_under_test", _path)
        _sm = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_sm)
        sc = _sm

        builtin_import = builtins.__import__

        # ① 真部署时序：无候选模块时先调安装 ⟹ _REGISTERED 恒 False
        sc._install_kv_geom_probe()
        assert sc._KV_GEOM_NS is not None, "runpy 命名空间应被缓存"
        _sfn = sc._KV_GEOM_NS["_install_probe"]
        _storefn = sc._KV_GEOM_NS["_install_store_probe"]
        # ★runpy.run_path 返回的 ns 是函数 __globals__ 的副本 ⟹ 权威标志读 fn.__globals__
        assert _sfn.__globals__.get("_REGISTERED") is False, \
            "无候选模块时结构登记器必须保持未装（否则断言失真）"
        assert sc._KV_GEOM_DEFERRED_IMPORT_ARMED is True, "延迟补装钩子应已武装"

        # ② 注入"后加载"的假 kv_p2p 模块（真部署 = 引擎初始化时 vllm 才 import）
        modname = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"
        class _MW:
            @staticmethod
            def register_kv_caches(self, kv_caches):
                return kv_caches
        class _Recv:
            def __init__(self):
                self.decoder = None
            def _transfer_kv_cache_all_groups(self, req_meta):
                return req_meta
        fake = types.ModuleType(modname)
        fake.MooncakeConnectorWorker = _MW
        fake.KVCacheRecvingThread = _Recv
        sys.modules[modname] = fake

        import json as _j   # 触发一次真实 import ⟹ 延迟补装应执行
        assert _sfn.__globals__.get("_REGISTERED") is True, \
            "kv_p2p 模块加载后结构登记器必须补装成功（而非仍 False）"
        wrapped = getattr(_MW.register_kv_caches, "_struct_wrapped", False)
        assert wrapped is True, "worker.register_kv_caches 应被只读包装"

        # ③ store 模块（C48-SMG 形态）加载后补装 + 装完还原 builtins.__import__
        smod = ("vllm_ascend.distributed.kv_transfer.kv_pool"
                ".ascend_store.ascend_store_connector")
        class _AC:
            @staticmethod
            def register_kv_caches(self, kv_caches):
                return kv_caches
        sfake = types.ModuleType(smod)
        sfake.AscendStoreConnector = _AC
        sys.modules[smod] = sfake
        import codecs as _c   # 再触发一次 ⟹ store 补装 + 双完成 ⟹ 还原
        assert _storefn.__globals__.get("_STORE_REGISTERED") is True, \
            "AscendStoreConnector 加载后 store 登记器应补装成功"
        assert builtins.__import__ is builtin_import, \
            "struct+store 都装完后必须还原 builtins.__import__（零残留）"

        print("LAZY_OK")
    ''').replace("<MP>", repr(ROOT)).replace("<MB>", repr(HARDENING_ROOT))


def test_cv7_lazy_install_real_deploy_timing():
    """真 sitecustomize + 真 registrar + 延迟补装：候选后加载也能装上（子进程）。"""
    proc = subprocess.run(
        [sys.executable, "-c", _driver()],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert proc.returncode == 0, \
        f"driver 失败 rc={proc.returncode}\n---stderr---\n{proc.stderr}\n---stdout---\n{proc.stdout}"
    assert "LAZY_OK" in proc.stdout, f"'LAZY_OK' 未打印\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_cv7_lazy_install_does_not_arm_without_geom_probe_env():
    """不设 MOCK_VALIDATE/MOCK_PROBE_KV_GEOM 时，主进程不武装钩子（零副作用）。"""
    code = textwrap.dedent(r"""
        import builtins, importlib.util, os, sys
        sys.path.insert(0, <MP>)
        sys.path.insert(0, <MB>)
        os.environ.pop("MOCK_VALIDATE", None)
        os.environ.pop("MOCK_PROBE_KV_GEOM", None)
        os.environ["MOCK_AUTOLOAD"] = "0"
        _path = os.path.join(<MP>, "sitecustomize.py")
        _spec = importlib.util.spec_from_file_location("mock_sc_noarm", _path)
        _sm = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_sm)
        sc = _sm
        b0 = builtins.__import__
        assert sc._KV_GEOM_DEFERRED_IMPORT_ARMED is False, \
            "非探测环境不应武装延迟补装（避免污染 pytest 进程）"
        assert builtins.__import__ is b0, "非探测环境不包装 builtins.__import__"
        print("NOARM_OK")
    """).replace("<MP>", repr(ROOT)).replace("<MB>", repr(HARDENING_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert proc.returncode == 0, \
        f"driver 失败 rc={proc.returncode}\nstderr:\n{proc.stderr}"
    assert "NOARM_OK" in proc.stdout


def test_cv7_lazy_install_wraps_each_candidate_late_loaded():
    """候选 A（hybrid）先装、候选 B（plain，C48-SMG 真运行）**后加载** ⟹ B 的
    worker 与 KVCacheRecvingThread 也必须被幂等补装（循环 D 修复：#430）。

    此前 `_install_probe` 被 `_REGISTERED` 闩死 ⟹ 首个候选成功后 plain 后加载永
    漏包装 ⟹ C48-SMG 下 producer（kv_producer）声明从未登记、sidecar 恒缺、CV7
    跨进程通道断 ⟹ 本次：每次 import 只要有候选在场就重调 `_install_probe`，其内部
    按**每个候选**幂等补装 worker + recv 通道。
    """
    code = textwrap.dedent(r"""
        import builtins, importlib.util, os, sys, types
        sys.path.insert(0, <MP>)
        sys.path.insert(0, <MB>)
        _path = os.path.join(<MP>, "sitecustomize.py")
        _spec = importlib.util.spec_from_file_location("mock_sc_multi", _path)
        _sm = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_sm)
        sc = _sm

        def _mk(modname, wname):
            class _W:
                @staticmethod
                def register_kv_caches(self, kv_caches):
                    return kv_caches
            class _R:
                def __init__(self):
                    self.decoder = None
                def _transfer_kv_cache_all_groups(self, req_meta):
                    return req_meta
            fake = types.ModuleType(modname)
            setattr(fake, wname, _W)
            fake.KVCacheRecvingThread = _R
            sys.modules[modname] = fake
            return _W, _R

        H = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"
        P = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"

        # ① 无候选时安装 ⟹ 未装 + 延迟补装已武装
        sc._install_kv_geom_probe()
        _sfn = sc._KV_GEOM_NS["_install_probe"]
        assert _sfn.__globals__.get("_REGISTERED") is False

        # ② 候选 A（hybrid）先加载 ⟹ 补装成功（A worker 被包装）
        WA, RA = _mk(H, "MooncakeConnectorWorker")
        import json as _j1
        assert _sfn.__globals__.get("_REGISTERED") is True
        wrappedA = getattr(WA.register_kv_caches, "_struct_wrapped", False)
        assert wrappedA is True, "候选A worker 应先被包装"
        assert getattr(RA, "_struct_meta_wrapped", False) is True, "候选A recv 应先包装"

        # ③ 候选 B（plain）**后加载** ⟹ 再触发 import ⟹ B 也被幂等补装（本次修复）
        WB, RB = _mk(P, "MooncakeConnectorWorker")
        import codecs as _j2
        wrappedB = getattr(WB.register_kv_caches, "_struct_wrapped", False)
        assert wrappedB is True, "候选B（plain）worker 必须被补装（循环D修复核心）"
        assert getattr(RB, "_struct_meta_wrapped", False) is True, "候选B recv 必须被补装"

        print("MULTI_OK")
    """).replace("<MP>", repr(ROOT)).replace("<MB>", repr(HARDENING_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert proc.returncode == 0, \
        f"driver 失败 rc={proc.returncode}\n---stderr---\n{proc.stderr}\n---stdout---\n{proc.stdout}"
    assert "MULTI_OK" in proc.stdout, \
        f"MULTI_OK 未打印\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
