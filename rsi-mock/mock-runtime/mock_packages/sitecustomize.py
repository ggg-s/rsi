"""sitecustomize: 当本目录在 PYTHONPATH 时，Python 启动自动执行。

对照 doc 27 §2.5 / §R6「注入方式选择」——仅在 ``MOCK_AUTOLOAD=1`` 时自动安装，
避免影响非 mock 的普通 Python 进程。

★vllm CLI 是新进程、主进程里的 ``install()`` 传不过去，故必须靠本文件在每个
Python 进程启动时补装（``MOCK_AUTOLOAD=1`` 由 ``scripts/start_common.sh`` 导出）。

## F13（2026-09-20 容器内亲验）：第三方探测子进程会**截获我们的启动日志** ⟹ 引擎启动失败

**现象**：Prefiller 起 engine core 时报

    Exception in thread Thread-1 (_report_usage_worker):
      vllm/usage/usage_lib.py:217  info = cpuinfo.get_cpu_info()
      json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

随后 `EngineCore` 判 **"WorkerProc initialization failed due to an
exception in a background process"** ⟹ 整个引擎起不来（**不是**遥测可忽略的噪声：
vllm 的 `WorkerProc` 会监控后台线程存活，线程一死即判 worker 失败）。

**根因链**（逐条亲验）：
1. ``cpuinfo.get_cpu_info()`` 的实现是 **重新执行自己**探测硬件
   （``cpuinfo/cpuinfo.py:2743``）：
   ``Popen([sys.executable, __file__, "--json"], stdout=PIPE, stdin=PIPE)``
   —— 它把子进程 **stdout 当 JSON 解析**。
2. 子进程的 ``PYTHONPATH`` **继承了本目录**且 ``MOCK_AUTOLOAD=1`` 也继承
   ⟹ 子进程启动时**照样**执行本 sitecustomize ⟹ ``mock_bootstrap.install()``
   ⟹ import vllm 平台插件 ⟹ **6 行 ``INFO`` 日志经 ``logging.StreamHandler``
   打进子进程 stdout**（实测：``logging→StreamHandler.emit`` 是唯一写入源）。
3. 子进程 stdout = ``"INFO 09-20 ...\n...\n"``（**不是** JSON）⟹
   ``json.loads`` 抛 ``JSONDecodeError``（char 0 = 首个字符就不是 JSON）。
4. ★**为何原文还能"继续加载权重"却没救回来**：该异常发生在一个
   ``daemon=True`` 线程（``usage_lib.py:160``），主线程继续跑
   （日志里紧接着就是 ``Loading safetensors checkpoint shards``）；
   但 vllm 的 ``multiproc_executor.WorkerProc.wait_for_ready`` 已在监控
   **后台进程异常** ⟹ 判定 worker 初始化失败 ⟹ 引擎主动 shutdown
   （``SIGTERM``→``SIGKILL``）。**故该异常虽在 daemon 线程，仍是致命错误。**

**修法**：sitecustomize 在**探测子进程**里**不安装** mock —— 判据取
``sys.argv``：cpuinfo 的探测子进程是
``[<python>, ".../cpuinfo/cpuinfo.py", "--json"]``，
而 mock 服务的主程序是 ``vllm serve ...``（argv[0] 不带 cpuinfo 路径）。
★只跳过**明确的探测子进程**（保守白名单），其余进程行为不变。
"""

import os
import sys

# ★F13：cpuinfo 式探测子进程的白名单判据。
#   为何用 argv 判而非"是否在子进程"：mock 服务本身也跑在多进程 worker 里，
#   那些 worker **必须**安装 mock（真源码在那里跑）；只有**与 mock 无关的
#   第三方探测子进程**必须放行。cpuinfo 的自我探测是唯一已知形态
#   （`[python, .../cpuinfo/cpuinfo.py, --json]`），按脚本名精确匹配。
_PROBE_MARKERS = ("cpuinfo.py", "cpuinfo/__init__.py")

# ★E4-8（2026-09-21）：`MOCK_VALIDATE=1` 时额外装阶段 5 的**行为校验器**。
#
# **为什么必须在此处装**：`vllm serve` 是**新进程**，主进程里的 `install()`
# 传不过去（见文件开头）。而 E4-8 要求"真 P/D 进程里门① 计数 + 门② 零违例"
# ⟹ 校验器必须在 CLI 进程及其 worker 里就位。
#
# **为什么监控得到**（容器内亲验，非推断）：`mock_bootstrap.install()` 第 2.5 步
# 遮蔽 `sys.modules["mooncake.engine"]` ⟹ **真连接器 `MooncakeConnectorWorker`
# 的 Python 逻辑照常跑**（一行未改），但它构造的 `TransferEngine` 是
# `mock_mooncake.fake_engine` ⟹ 每次 KV 传输都经
# `mock_mooncake.contract.on_transfer` ⟹ 正是校验器的唯一入口。
# 实测：`mooncake.__file__ is None` + `TransferEngine.__module__ ==
# "mock_mooncake.fake_engine"` + `contract._HOOK_ENABLED is True`。
#
# **本文件的判定口径**：`MOCK_VALIDATE` 值**恰为 `"1"` 才算开**（未设/其他值=关）。
# ★**部署时的默认值由 `scripts/start_common.sh` 决定** —— 那里是
# `MOCK_VALIDATE="${MOCK_VALIDATE:-1}"` = **默认开**（E4-8 要求真 P/D 进程
# 有门②监控点）。本文件**不设默认**，避免与部署配置"两处各说一套"
# （验证代理 2026-09-21 指出该注释曾误写"默认关"与脚本矛盾，已订正）。
# ★**为什么要可关**：违例是**先记账后 raise**（`hardening._violate`）⟹ 会
# **阻断**真请求；做"有校验 vs 无校验"对照实验时需设 `MOCK_VALIDATE=0`。
_VALIDATE_ENV = "MOCK_VALIDATE"

# ★C48-SMG（2026-10-20，task #419）：
# `AscendStoreConnector` 的 `MooncakeBackend` 真代码在构造时无条件
# `MooncakeStoreConfig.load_from_env()`（`mooncake_backend.py:65/324-329`），
# 要求 `MOONCAKE_CONFIG_PATH` env 指向一个 json。mock 用「随仓 config + setdefault」
# （不 patch 真代码）：外部 mooncake 库已由 `mock_mooncake.install()` 遮蔽
# （`store.setup` 返回 0），唯一缺的就是这个 env。
# ★作用域：`MOCK_AUTOLOAD=1` 门控内 ⟹ 非 mock python 进程不受影响；
#   setdefault（用户已显式设置则尊重）⟹ spawn 子进程经 `os.environ` 继承。
_MOONCAKE_CFG_ENV = "MOONCAKE_CONFIG_PATH"


def _ensure_mooncake_store_config() -> None:
    """提供 `MOONCAKE_CONFIG_PATH` 指向 mock 的最小合法 mooncake store 配置。"""
    cfg = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "mock_mooncake", "mooncake_config.mock.json",
    )
    os.environ.setdefault(_MOONCAKE_CFG_ENV, cfg)


def _install_validators() -> None:
    """装行为校验器（门② 依据）。失败不阻断解释器启动。

    ★依赖方向：加严层（hardening）是**独立仓**，mock 只在用户显式要求
    （``MOCK_VALIDATE=1``）时帮它启动一下。没装 hardening 时静默跳过 ——
    这不是错误，是「只用 mock」的正常配置。
    """
    try:
        import hardening
    except ImportError:
        return  # 未装加严层仓：纯 mock 运行
    try:
        hardening.install()
        hardening.set_enabled(True)
    except Exception as exc:  # noqa: BLE001 - 同 main 的容错口径
        print(f"[sitecustomize] hardening install failed: "
              f"{type(exc).__name__}: {exc}")


# ★任务 #160（2026-09-23）：`MOCK_PROBE_KV_GEOM=1` 时装 **KV 几何可达性探针**。
#
# **目的**：验证方案 (甲)——mock 能否在**不改真源码一行**的前提下，于
# `MooncakeConnectorWorker.register_kv_caches` 入口接住 `kv_caches` 字典，
# 从而直接读出每层的 dtype/shape/stride（**张量自带属性**）。
#
# **为何这是可靠落点**（亲验 `mooncake_hybrid_connector.py:1626-1710`）：真源码
# 在该函数里**本来就算出了全部几何**并存进 `self.block_len_per_addr` /
# `block_stride_per_addr` / `kv_caches_base_addr` / `addr_group_idx`，**还传给了
# `KVCacheRecvingThread`** ⟹ 信息**没丢**，只是 `global_te.register_buffer`
# 那步只下沉 `(ptr,size)`。故 mock 从入口接住即可。
#
# **为何必须在此处装**：同 `_install_validators` —— `vllm serve` 是新进程，
# 主进程的 install 传不过去；且探针要装在 **bootstrap 之后**（那时
# `vllm_ascend.*` 才可 import；探针只读包装，幂等）。
#
# **默认关**（未设/非 1 即不装）⟹ 不影响正常测试与生产部署。
_PROBE_KV_GEOM_ENV = "MOCK_PROBE_KV_GEOM"


_KV_GEOM_NS = None  # struct_registrar 模块命名空间缓存（避免双开关时重复执行）
_KV_GEOM_DEFERRED_IMPORT_ARMED = False  # 延迟补装钩子只武装一次


def _arm_geom_deferred_install(ns: dict) -> None:
    """★★循环 D（2026-10-21）真部署修复：结构登记器**延迟补装**。

    ## 为什么需要本钩子（亲验根因，见 docs/50-48 §4.5 / UP-009 §10）

    `_install_probe`/`_install_store_probe` 用的是**被动 `sys.modules` 探测**
    （本地无 vllm 时不能主动 import，否则拉重依赖报错）。但 `sitecustomize` 在
    **解释器启动时**（`vllm serve` import vllm 前）执行 ⟹ 此刻 kv_p2p / store
    模块**必不在** `sys.modules` ⟹ 打印 `[struct] 未装` 并返回、`_REGISTERED`
    恒 False、**永不重试** ⟹ **CV7 强校验在真部署（DSV4/GLM）全程静默不激活**
    （进程内单测先 import 假模块再装 ⟹ 全绿，掩盖真部署失效 —— "只有真跑才暴露"）。

    ## 做法

    包装 `builtins.__import__`：每次 import 完成后，若 kv_p2p/store 候选模块
    **现已真正加载**而对应登记器仍未装 ⟹ 补调对应 `_install_probe` /
    `_install_store_probe` 一次（两者幂等：以 `_REGISTERED`/`_STORE_REGISTERED`
    门控，装入即返回）。两者都装完 ⟹ **还原** `builtins.__import__`（零残留）。
    失败仅吞异常不阻断 import。

    ★结构性判据（非名字清单，对齐 CLAUDE.md 硬约束）：钩子判据 = "某具体模块
    **是否已在 sys.modules**"（结构性加载事件），不是"一批要拦的帧名"。
    """
    global _KV_GEOM_DEFERRED_IMPORT_ARMED
    if _KV_GEOM_DEFERRED_IMPORT_ARMED:
        return
    _KV_GEOM_DEFERRED_IMPORT_ARMED = True

    import builtins

    orig_import = builtins.__import__
    store_modname = ("vllm_ascend.distributed.kv_transfer.kv_pool"
                     ".ascend_store.ascend_store_connector")

    # ★★★完成判据一律读 `fn.__globals__`（唯一权威）：`global _REGISTERED`
    #   更新的是**函数自己的 globals**，`ns['_REGISTERED']` 未必同步
    #   （早先用 `runpy.run_path` 时它的 dict 是 globals 的副本，读 ns 恒 False）。
    struct_fn = ns.get("_install_probe")
    store_fn = ns.get("_install_store_probe")
    struct_flag = lambda: bool(getattr(struct_fn, "__globals__", {}).get("_REGISTERED"))  # noqa: E731
    store_flag = lambda: bool(getattr(store_fn, "__globals__", {}).get("_STORE_REGISTERED"))  # noqa: E731

    def _maybe_finish() -> None:
        done_struct = struct_flag()
        done_store = store_flag()
        # ★循环D（2026-10-21）：只要任一候选模块在场就**每次 import 都重调**
        #   `_install_probe`（其内部幂等：按候选补装新出现的 worker/recv，一次性部分
        #   闩住）—— 此前被 `not done_struct` 挡住 ⟹ C48-SMG 若 hybrid 先加载、
        #   plain（MooncakeConnectorV1 真运行）后加载 ⟹ plain 的 worker 永漏包装。
        cand = ns.get("_candidate_kv2p2_modules")
        if callable(cand) and cand() and callable(struct_fn):
            try:
                struct_fn()  # 幂等；失败留给下次 import 再试
            except Exception:  # noqa: BLE001
                pass
        done_struct = struct_flag()
        if not done_store and store_modname in sys.modules and callable(store_fn):
            # ★类在场才重试：模块已入 sys.modules 但 `AscendStoreConnector` 类缺失
            #   ⟹ 类不会凭空再出现（模块已执行完）⟹ 每次 import 都重调只会刷屏
            #   `AscendStoreConnector 类缺失`（实测 32×）⟹ 缺类时静默跳过。
            if hasattr(sys.modules.get(store_modname), "AscendStoreConnector"):
                try:
                    store_fn()  # 幂等
                except Exception:  # noqa: BLE001
                    pass
                done_store = store_flag()
        if done_struct and done_store:
            builtins.__import__ = orig_import  # ★装完还原，零残留

    def _deferred_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        mod = orig_import(name, globals, locals, fromlist, level)
        try:
            _maybe_finish()
        except Exception:  # noqa: BLE001 - 补装失败绝不影响 import 本身
            pass
        return mod

    builtins.__import__ = _deferred_import


def _install_kv_geom_probe() -> None:
    """装 **KV 结构登记器**（只读；失败不阻断解释器启动）。

    ★任务 #160/#161（2026-09-23）：包装 `MooncakeConnectorWorker.register_kv_caches`
    （真类名，非文件名猜），把「D 实际结构」与「本端声明」登记给 CV7-强校验。
    ★任务 #161 续（2026-09-24，主人裁定"建跨进程声明通道"）：**另**包装该 worker
    的 `decoder`（只读代理），从真控制面 `_get_remote_metadata` 收到的 `agent_meta`
    登记**对端（P）声明真值**（`source="remote-channel"`）—— 补上真源码
    `:991-992` 丢弃 `block_lens`/`block_size`/`num_blocks` 造成的**真 P-vs-D
    结构比对缺依据**。原为可行性探针（`_probe_kv_geometry.py`），已验证方案甲成立
    后升级为本登记器。

    ★★循环 D（2026-10-21）：本函数末尾新增 `_arm_geom_deferred_install` ——
    真部署里 sitecustomize 早于 vllm import，被动 `sys.modules` 探测必落空；
    延迟补装确保 kv_p2p/store 模块真加载后 CV7 登记器**能装上**（见该函数文档）。
    """
    try:
        global _KV_GEOM_NS
        if _KV_GEOM_NS is None:
            # ★依赖方向 hardening → mock：结构登记器属**加严层的采集侧**，住在
            #   `hardening` 包里。mock 只在用户显式要求校验
            #   （`MOCK_VALIDATE=1` / `MOCK_PROBE_KV_GEOM=1`）时才去把它拉起来；
            #   未装加严层仓（纯 mock 运行）⟹ 本函数静默返回，行为与无校验一致。
            try:
                import hardening.struct_registrar as _sr  # noqa: PLC0415
            except ImportError:
                return
            _KV_GEOM_NS = vars(_sr)
        ns = _KV_GEOM_NS
        install = ns.get("_install_probe")
        if callable(install):
            install()
        # ★★2026-10-20（C48-SMG 形态）：AscendStoreConnector 结构登记（只读）。
        #   C48-SMG 顶层 MultiConnector 内嵌 `AscendStoreConnector`（P 侧
        #   consumer_is_to_load/put=true），包装其 `register_kv_caches:206`
        #   让 `_register` 收到 store 端本端结构（CV7 对 store 形态不再盲区）。
        sinst = ns.get("_install_store_probe")
        if callable(sinst):
            sinst()
        # ★★2026-09-24：offload（CPU↔NPU）通路校验（主人决策补齐档1/2/3）。
        #   包装 `SimpleCPUOffloadNPUWorker.register_kv_caches` 登记段几何，
        #   并把 `p4_ops` 的空桩（cv1_batch/cv2_identity）换成真校验器。
        off = ns.get("_install_offload_probe")
        if callable(off):
            off()
        try:
            import hardening as _mv  # 未装加严层仓时由外层 try 兜住
            hook = getattr(_mv, "install_offload_hook", None)
            if callable(hook):
                hook()
            # ★T4（2026-09-30）：CV8 换出**决策**挂点 —— 包装真
            #   `SimpleCPUOffloadScheduler.build_connector_meta`，在决策出口
            #   观察"换哪块、换到哪"的产物（观察式，不阻断真源码）。
            #   本机无 vllm ⟹ 静默返回 False（不是失败）。
            dhook = getattr(_mv, "install_offload_decision_hook", None)
            if callable(dhook):
                dhook()
            # ★★2026-10-13（L5 根治）：offload **物理搬运执行**落盘 —— 包装
            #   真源码 `copy_blocks`（唯一搬运入口），无条件落盘
            #   `MOCK_OFFLOAD_LEDGER`。★为什么需要：L5 原判据源 p4 账本被 C 产物
            #   `libvllm_ascend_C.so`（`torch_binding.cpp:2993` 自注册 CPU impl）
            #   短路 ⟹ 恒 0 ⟹ 假 NA。详见 `install_offload_exec_hook` 文档。
            ehook = getattr(_mv, "install_offload_exec_hook", None)
            if callable(ehook):
                ehook()
            # ★★2026-10-22（B3，#445）：AscendStore store/load 失败显式化挂点
            #   （CV9）——包 `record_failed_blocks`（写）/`KVPoolWorker.
            #   get_block_ids_with_load_errors`（消）/`RecomputeScheduler.
            #   _handle_invalid_blocks`（重算闭环），失败块落
            #   `MOCK_ASCEND_STORE_FAIL_LEDGER`。仅 c48smg（AscendStore 卸载端）变体
            #   有意义；其余变体无 store 链，不挂（零行为变化）。
            if os.environ.get("MOCK_KV_CONNECTOR") == "c48smg":
                shook = getattr(_mv, "install_store_load_failure_hook", None)
                if callable(shook):
                    shook()
            # ★★2026-11-23（CV10–CV12）：账本交接 / 页记账 / flush 窗口三个
            #   结构性挂点。全部尽力而为（无 vllm 类/字段 ⟹ 返回 False，记 NA），
            #   不改被测决策：
            #   * CV10 包装 `generate_scheduler_kv_cache_config`（raw→flat 接缝）；
            #   * CV11 包装 offload store 准备点 + 混合协调器命中点；
            #   * CV12 包装 offload worker 的 `_flush_and_sync_all` 窗口；
            #   * CV14 包装 `BlockPool.get_new_blocks`（分配请求量 / 返回 id /
            #     空闲计数 vs free 链表实际长度；抓 n<=0 与 fake tail）。
            for _name in ("install_config_handoff_hook",
                          "install_page_accounting_hook",
                          "install_flush_window_hook",
                          "install_allocator_conservation_hook"):
                _hook = getattr(_mv, _name, None)
                if callable(_hook):
                    _hook()
        except Exception as exc2:  # noqa: BLE001
            print(f"[sitecustomize] offload hook install failed: "
                  f"{type(exc2).__name__}: {exc2}")
        # ★★循环 D（2026-10-21）：真部署 KV 模块延迟补装（见 `_arm_geom_deferred_install`）。
        _arm_geom_deferred_install(ns)
    except Exception as exc:  # noqa: BLE001 - 同 main 的容错口径
        print(f"[sitecustomize] struct registrar install failed: "
              f"{type(exc).__name__}: {exc}")


def _is_probe_subprocess() -> bool:
    """判断当前进程是否为第三方（非 mock 服务）的探测子进程。

    Returns:
        True 表示**不应**安装 mock（避免污染其 stdout 契约）。
    """
    if not sys.argv:
        return False
    script = sys.argv[0] or ""
    # 只认脚本路径精确落到 cpuinfo 上；mock 服务主程序（vllm serve）不匹配
    return any(marker in script for marker in _PROBE_MARKERS)


def main() -> None:
    """入口（供显式调用；模块顶层亦直接执行）。"""
    if os.environ.get("MOCK_AUTOLOAD", "0") != "1":
        return
    if _is_probe_subprocess():
        return
    _ensure_mooncake_store_config()
    try:
        from mock_bootstrap import install

        install(float(os.environ.get("MOCK_NPU_MEM_GB", "64")))
    except Exception as exc:  # noqa: BLE001 - sitecustomize 不得阻断解释器启动
        print(f"[sitecustomize] mock autoload failed: {type(exc).__name__}: {exc}")
    # ★E4-8：校验器要在 bootstrap 之后装（它替换 contract 的占位三元素）
    if os.environ.get(_VALIDATE_ENV, "0") == "1":
        _install_validators()
        # ★任务 #160/#161：CV7-结构强校验需要「本端实际结构」+「P 声明结构」，
        #   二者都不在 `on_transfer` 的地址表里 ⟹ 随校验器一起装**结构登记器**
        #   （只读包装 register_kv_caches；见 `_struct_registrar.py`）。
        _install_kv_geom_probe()
    # ★独立开关（排查/单测用，不必开全部校验器）
    if os.environ.get(_PROBE_KV_GEOM_ENV, "0") == "1":
        _install_kv_geom_probe()
    # ★★临时只读诊断探针（任务 #299，切开「决策已产生、执行未走完」的断点）。
    #   `MOCK_OFFLOAD_EXEC_PROBE=1` 时装；跑完即撤（不改真源码，只包 worker 侧
    #   bind_connector_metadata/get_finished + MultiConnector.bind，打关键量）。
    if os.environ.get("MOCK_OFFLOAD_EXEC_PROBE", "0") == "1":
        try:
            import runpy as _rp
            _pp = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "scripts", "offload_exec_probe.py",
            )
            _rp.run_path(_pp, run_name="offload_exec_probe_run")
        except Exception as _e:  # noqa: BLE001
            print(f"[sitecustomize] offload exec probe failed: "
                  f"{type(_e).__name__}: {_e}")
    # ★★2026-10-20（任务 #407 取证）：CPU 大算子记账探针（查找"真机归 NPU、
    #   mock 却落 CPU 真算"的裸 torch 大算子漏网点）。独立开关
    #   `MOCK_BIGOP_CPU_PROBE=1`，默认关闭，不影响现有行为。
    if os.environ.get("MOCK_BIGOP_CPU_PROBE", "0") == "1":
        try:
            import mock_torch_npu.bigop_cpu_probe as _probe
            _probe.install()
        except Exception as _e:  # noqa: BLE001
            print(f"[sitecustomize] bigop cpu probe failed: "
                  f"{type(_e).__name__}: {_e}")
    # ★★2026-10-21（#428 循环B）：PP 段间 intermediate 传输形状取证探针。
    #   `MOCK_PP_INT_DEBUG=1` **或哨兵文件** `<仓根>/tmp/.pp_int_probe_on`
    #   时装（默认关）；哨兵文件用于绕开 worker spawn 环境变量未必透传的问题
    #   （#429 实证：gate-hit 仅 6 条 vllm、probe 在 worker 未装载）。只读包装
    #   `sync_and_slice_intermediate_tensors`（见 `scripts/pp_int_probe.py`）。
    #   ★哨兵路径随仓根走（2026-11-16 拆仓修正）：原硬编码 /mock_910b 会让别人
    #     的仓库永远命中不了，且旧容器残留的哨兵会去加载本仓不存在的探针。
    _pp_root = os.environ.get("MOCK_ROOT") or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    _pp_sentinel = os.path.join(_pp_root, "tmp", ".pp_int_probe_on")
    _pp_env_on = os.environ.get("MOCK_PP_INT_DEBUG", "0") == "1"
    if _pp_env_on or os.path.exists(_pp_sentinel):
        _pp = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "scripts", "pp_int_probe.py",
        )
        if os.path.exists(_pp):
            try:
                with open("/tmp/pp_int_gate_hit.txt", "a") as _pf:
                    _pf.write(f"gate argv0={sys.argv[0]}\n")
            except Exception:  # noqa: BLE001 - 标记文件失败不阻断
                pass
            try:
                import runpy as _rp
                _rp.run_path(_pp, run_name="pp_int_probe_run")
            except Exception as _e:  # noqa: BLE001
                print(f"[sitecustomize] pp int probe failed: "
                      f"{type(_e).__name__}: {_e}")
        elif _pp_env_on:  # 显式开调试却缺探针才告警；残留哨兵触发时静默
            print(f"[sitecustomize] MOCK_PP_INT_DEBUG=1 但探针脚本缺失: {_pp}")
    # ★★2026-10-20（任务 #407）：裸 torch 标准大算子「NPU 语义」守卫
    #   （docs/50-44 方案 A）。默认强拦（MOCK_BIGOP_STD_GUARD=1）；
    #   与 `_install_validators` 同节奏 —— 需在 bootstrap 之后装。
    if os.environ.get("MOCK_BIGOP_STD_GUARD", "1") != "0":
        try:
            import mock_torch_npu.std_op_npu_guard as _stdnpug
            _stdnpug.install()
            # ★2026-10-29 #512「守卫缺口」修复第一步：worker 模型参数全量 NPU
            #   语义登记（`MOCK_BIGOP_STD_PARAM_MARK=1` 开，默认关）。惰性 wrap
            #   load_model，只在 vllm_ascend 引导链加载后生效；不主动 import。
            _stdnpug.install_worker_param_mark()
            # ★★2026-10-29 #512 根因修复：模型 forward 上下文语义。wrap
            #   NPUModelRunner._model_forward ⟹ depth>0 期间一切张量视为 NPU 语义
            #   ⟹ forward 内 mm/@/add/F.linear 全短路 zeros（GLM 稳态 decode
            #   forward 的 75 次 mm≈153ms 直接归零），不依赖中间激活标记传播。
            #   随守卫默认开、幂等、惰性 watch，不主动 import vllm。
            _stdnpug.install_model_fwd_context()
        except Exception as _e:  # noqa: BLE001
            print(f"[sitecustomize] std op npu guard failed: "
                  f"{type(_e).__name__}: {_e}")
    # ★★2026-10-29（#512）：守卫命中路径 + KV 传输墙钟打点诊断件。
    #   `MOCK_STEP_PROBE=1` 时装（默认关），monkey-patch 包装三段守卫 + 两段
    #   KV 传输，每 _FLUSH_EVERY 次记录落一行聚合 JSONL；纯诊断不改变行为。
    if os.environ.get("MOCK_STEP_PROBE", "0") == "1":
        try:
            import mock_torch_npu.perf_step_probe as _stepsp
            _stepsp.install()
        except Exception as _e:  # noqa: BLE001
            print(f"[step_probe] install failed: "
                  f"{type(_e).__name__}: {_e}")
    # ★2026-10-30（#558）：execute_model 前置分段计时（MOCK_SEG_TIMER=1 时对
    #   NPUModelRunner 6 前置方法打点 print `[seg]`，定位回放步剩余 160ms 归属）。
    if os.environ.get("MOCK_SEG_TIMER", "0") == "1":
        try:
            import mock_torch_npu.seg_timer as _segt
            _segt.install()
        except Exception as _e:  # noqa: BLE001
            print(f"[seg_timer] install failed: "
                  f"{type(_e).__name__}: {_e}")
    # ★2026-10-30（#558/#561）：_prepare_inputs / _build_attention_metadata 帧级子树
    #   trace（MOCK_PREP_TRACE / MOCK_ATTN_TRACE 任一开启时，sys.settrace 记账目标方法
    #   的 Python 调用树，定位逐 token/逐元素放大点；install() 内部按各自开关分流）。
    if os.environ.get("MOCK_PREP_TRACE", "0") == "1" or os.environ.get("MOCK_ATTN_TRACE", "0") == "1":
        try:
            import mock_torch_npu.prep_trace as _pt
            _pt.install()
        except Exception as _e:  # noqa: BLE001
            print(f"[prep_trace] install failed: "
                  f"{type(_e).__name__}: {_e}")


main()

# ★自适应跨版本兜底（feat/adaptive-mock-runtime）：
#   1. 避免 headless CPU 容器内 triton-ascend 调 get_arch() 返回 NULL 崩溃；
#   2. 避免 vllm 0.25+ 插件注册期间出现 vllm.v1 延迟属性缺失；
#   3. 确保 vllm 入场后 vllm_custom_ops F18 CPU 双 key 补齐与回填生效。
if os.environ.get("MOCK_AUTOLOAD") == "1":
    os.environ.setdefault("TRITON_ASCEND_ARCH", "Ascend910B3")
    try:
        import importlib as _il
        import vllm as _vllm_pkg
        if not hasattr(_vllm_pkg, "v1"):
            _vllm_pkg.v1 = _il.import_module("vllm.v1")
    except Exception:  # noqa: BLE001
        pass
    try:
        from mock_torch_npu import vllm_custom_ops as _vco
        _vco.install()
    except Exception:  # noqa: BLE001
        pass
