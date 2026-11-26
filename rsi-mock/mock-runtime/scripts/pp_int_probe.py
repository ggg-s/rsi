"""只读诊断探针：PP 段间 intermediate tensor 传输的形状取证（2026-10-21，#428 循环B / #429 UP-009 机制钉死）。

背景：GLM C48-SMG + MTP(spec P1/D3) E2E 真跑，P 侧 PP1 worker 在
`sync_and_slice_intermediate_tensors` 崩：
`RuntimeError: The size of tensor a (2) must match the size of tensor b (0)`
（dst 缓冲 2 行 vs src intermediate 0 行，`model_runner_v1.py:2907`）。

本探针包装 `NPUModelRunnerV1.sync_and_slice_intermediate_tensors` + `execute_model`，
打印：
  - EXEC 每步：pp_rank / step / total_num_scheduled_tokens / 每 req 行数 / 该步输入
    intermediate（IN_EMPTY=前段未传 intermediate/None）。
  - OUT 每步：execute_model 返回值形态 —— IntermediateTensors(各行数) /
    ModelRunnerOutput(EMPTY/非空, 0-token no_forward 形态) / None。
  - SYNC/CRASH：sync 调用现场（保留原功能）。
只读（不改真源码、不阻断）。env `MOCK_PP_INT_DEBUG=1` 时装。

★惰性触发：sitecustomize 在进程启动**最早期**执行，届时
`vllm_ascend.worker.model_runner_v1` 尚未 import ⟹ 此处 **轮询 `sys.modules`**
（不触发 import、避免循环加载），引擎导入该模块后自动包装，幂等。

★2026-10-21 #429 修正：`SchedulerOutput.num_scheduled_tokens` 是 `dict[str,int]`
 ⟹ 旧版 `list(map(int, nst))` 对 dict 迭代到 req_id 抛 ValueError 被静默吞掉
 ⟹ EXEC 一行都没打（C1c 只剩 SYNC/CRASH）。改取 total + values。
★加 OUT 捕获：非末段 rank 的 execute_model 返回 IntermediateTensors（前段发往后段的
东西）；0-token 步走 kv_connector_no_forward 返回空 ModelRunnerOutput（不含
intermediate）—— 两者可直接区分候选分支 (a) 0-token 空步 vs (b) SP 丢行。
"""

import os as _os

_PID = _os.getpid()
# 落盘目录随仓根走（不再硬编码 /mock_910b）：显式 MOCK_ROOT 优先，否则由本文件
# 位置推导（<仓根>/scripts/ 上跳一级）。目录不存在时退回系统临时目录 —— 探针是
# 可选调试资产，不能因为落盘路径不可写而打断被测进程。
_MOCK_ROOT = _os.environ.get("MOCK_ROOT") or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))
)
_TMP_DIR = _os.path.join(_MOCK_ROOT, "tmp")
try:
    _os.makedirs(_TMP_DIR, exist_ok=True)
except Exception:  # noqa: BLE001
    _TMP_DIR = _os.path.join("/tmp", f"mock_pp_int_{_PID}")
    _os.makedirs(_TMP_DIR, exist_ok=True)
_PROBE_LOG = _os.path.join(_TMP_DIR, f"pp_int_dbg_{_PID}.log")
_ERR_LOG = _os.path.join(_TMP_DIR, f"pp_int_probe_err_{_PID}.log")
_TARGET = "vllm_ascend.worker.model_runner_v1"
_MAX_EXEC_STEPS = 500  # 崩溃前步骤通常极少；留足余量覆盖长跑


def _log_err(msg: str) -> None:
    try:
        with open(_ERR_LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:  # noqa: BLE001
        pass


def _iter_items(it):
    """IntermediateTensors.items() 或 .tensors.items() 统一入口。"""
    try:
        return it.items()
    except AttributeError:
        return it.tensors.items()


def _rows(it):
    """把 intermediate 各 key 行数展成 'k=rows' 串；None → 'None'。"""
    if it is None:
        return "None"
    try:
        return ",".join(f"{k}={v.shape[0]}" for k, v in _iter_items(it))
    except Exception:  # noqa: BLE001
        return f"<? {type(it).__name__}>"


def _describe_out(out) -> str:
    """execute_model 返回值形态描述。<INTER> 直接标 key=rows；空 output 标 EMPTY。"""
    if out is None:
        return "None(无返回/last-rank async)"
    name = type(out).__name__
    if name == "IntermediateTensors" or (hasattr(out, "tensors") and not name.endswith("Output")):
        return f"{name}{{{_rows(out)}}}"
    if name == "ModelRunnerOutput" or hasattr(out, "req_ids"):
        try:
            n = len(out.req_ids)
        except Exception:  # noqa: BLE001
            n = "?"
        kv = getattr(out, "kv_connector_output", None)
        kv_tag = ""
        if kv is not None:
            try:
                kv_tag = "" if kv.is_empty() else " kv_conn_out=nonempty"
            except Exception:  # noqa: BLE001
                kv_tag = " kv_conn_out=?"
        return f"{name}(req_ids={n}){kv_tag}"
    return name


def _patch(module, key: str = "") -> bool:
    """对已加载的 model_runner_v1 模块包装目标方法（幂等）。"""
    cls = None
    for name in ("NPUModelRunnerV1", "NPUModelRunner"):
        cls = getattr(module, name, None)
        if cls is not None:
            break
    if cls is None:
        return False

    # ---- 包装 sync_and_slice_intermediate_tensors（保留原取证） ----
    orig = getattr(cls, "sync_and_slice_intermediate_tensors", None)
    if orig is None:
        _log_err(f"NO_METHOD {_TARGET}.NPUModelRunnerV1")
        return

    def _wrapped(self, num_tokens, intermediate_tensors, sync_self):
        try:
            from vllm_ascend.utils import enable_sp

            tp = int(self.vllm_config.parallel_config.tensor_parallel_size)
            sp = bool(enable_sp(self.vllm_config))
            copy_len = (num_tokens + tp - 1) // tp if sp else num_tokens
            lines = [
                f"SYNC nt={num_tokens} sp={sp} tp={tp} copy_len={copy_len} sync_self={sync_self}",
            ]
            if intermediate_tensors is not None:
                for k, v in _iter_items(intermediate_tensors):
                    lines.append(f"  IN {k} shape={tuple(v.shape)} dtype={v.dtype}")
            bt = getattr(self, "intermediate_tensors", None)
            if bt is not None:
                for k, v in _iter_items(bt):
                    lines.append(f"  BT {k} shape={tuple(v.shape)} dtype={v.dtype}")
            with open(_PROBE_LOG, "a") as f:
                f.write("\n".join(lines) + "\n")
        except Exception as exc:  # noqa: BLE001 - 探针不得阻断
            _log_err(f"WRAP_ERR {type(exc).__name__}: {exc}")
        try:
            return orig(self, num_tokens, intermediate_tensors, sync_self)
        except Exception as exc:  # noqa: BLE001 - 崩溃现场取证后 re-raise
            try:
                with open(_PROBE_LOG, "a") as f:
                    f.write(
                        f"CRASH {type(exc).__name__}: {exc} "
                        f"(nt={num_tokens} sync_self={sync_self})\n"
                    )
                    bt = getattr(self, "intermediate_tensors", None)
                    if bt is not None:
                        for k, v in _iter_items(bt):
                            f.write(f"  BT {k} shape={tuple(v.shape)} dtype={v.dtype}\n")
            except Exception:  # noqa: BLE001
                pass
            raise

    _wrapped._mock_pp_int_dbg = True  # type: ignore[attr-defined]
    cls.sync_and_slice_intermediate_tensors = _wrapped

    # ---- 包装 execute_model（修正 nst 解析 + 捕获返回值） ----
    exc_orig = getattr(cls, "execute_model", None)
    if exc_orig is not None and not getattr(exc_orig, "_mock_pp_int_dbg", False):
        def _exec(self, scheduler_output, intermediate_tensors=None):
            show = True
            try:
                _STEP_CNT["v"] += 1
                if _STEP_CNT["v"] > _MAX_EXEC_STEPS:
                    show = False
                # PP rank 从 pp_group 取（vllm 0.23 ParallelConfig 无该字段）
                try:
                    from vllm.distributed.utils import get_pp_group
                    prank = int(get_pp_group().rank_in_group)
                except Exception:  # noqa: BLE001
                    prank = "?"
                total = getattr(scheduler_output, "total_num_scheduled_tokens", None)
                per = getattr(scheduler_output, "num_scheduled_tokens", None)
                if isinstance(per, dict):
                    per_int = [int(v) for v in per.values()]
                elif per is not None:
                    per_int = list(map(int, per))
                else:
                    per_int = "?"
                lines = [
                    f"EXEC pp={prank} step={_STEP_CNT['v']} total={total} per_req={per_int}:"
                    f" in_inter=<{_rows(intermediate_tensors)}>"
                ]
                if intermediate_tensors is None:
                    lines.append("  IN_EMPTY (intermediate_tensors=None)")
                if show:
                    with open(_PROBE_LOG, "a") as f:
                        f.write("\n".join(lines) + "\n")
            except Exception as exc:  # noqa: BLE001
                _log_err(f"EXEC_WRAP_ERR {type(exc).__name__}: {exc}")
            try:
                out = exc_orig(self, scheduler_output, intermediate_tensors)
            except Exception as exc:  # noqa: BLE001 - 崩溃透传，便于与 SYNC 日志配对
                _log_err(f"EXEC_CRASH {type(exc).__name__}: {exc}")
                raise
            if show:
                try:
                    with open(_PROBE_LOG, "a") as f:
                        f.write(f"  OUT {_describe_out(out)}\n")
                except Exception:  # noqa: BLE001
                    pass
            return out

        _exec._mock_pp_int_dbg = True  # type: ignore[attr-defined]
        cls.execute_model = _exec

    _log_err(
        "PATCHED_OK via " + key
        + " file=" + str(getattr(module, "__file__", "?"))
        + " pid=" + str(_PID)
    )
    return True


_SCANNED_KEYS: set = set()
_STEP_CNT: dict = {"v": 0}


def _scan_patch() -> bool:
    """广搜：扫描 sys.modules 里所有含 model_runner 的 key，找目标类（防别名/多 key）。"""
    import sys

    for key, mod in list(sys.modules.items()):
        if "model_runner" not in key or key in _SCANNED_KEYS:
            continue
        _SCANNED_KEYS.add(key)
        if _TARGET in key:
            _log_err(f"SCAN_HIT key={key} mod={mod} classes="
                     f"[{','.join(n for n in ('NPUModelRunnerV1', 'NPUModelRunner')
                                    if hasattr(mod, n))}]")
        if _patch(mod, key=key):
            return True
    return False


# ============================ 模型层行级追踪（#432 行级下钻） ============================
# 目标：PP0 首步（total=3, sp=True, tp=2）从 embedding 到末层的 hidden_states 行数逐层
# 序列，确定 0 行在哪个环节出现；并在 SP op（maybe_pad_and_reduce /
# maybe_all_gather_and_maybe_unpad）调用点记录进/出 + flash/pad/tp（真 impl 同式：
# reduce (N+pad)//tp / gather N*tp-pad，n=3,pad=2,tp=2 → round-trip 2 行，仅 n=1 归 0）。
_MODEL_TRACED: set = set()
_SP_CNT: dict = {"mp": 0, "mg": 0}
_LAYER_CNT: dict = {"v": 0}
_MAX_LAYER = 4000
_MAX_SP = 6000


def _sp_env() -> str:
    """兜底：容器内才取 SP 上下文；本机异常不阻断。"""
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        flash = bool(getattr(_EXTRA_CTX, "flash_comm_v1_enabled", None))
        pad = int(getattr(_EXTRA_CTX, "pad_size", 0) or 0)
    except Exception:  # noqa: BLE001
        flash, pad = False, 0
    try:
        # ★2026-10-22（#438）：与 mock SP fake 同修 —— `get_tensor_model_parallel_
        #   world_size` 必须从 `vllm.distributed` 导入（`vllm_ascend.utils` 无此符号
        #   ⟹ fallback tp=1 ⟹ 探针误报且之前掩盖 mock fake 同源 import bug）。
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = int(get_tensor_model_parallel_world_size())
    except Exception:  # noqa: BLE001 - 本机无 vllm ⟹ 不阻断
        tp = -1
    return f"flash={flash} pad={pad} tp={tp}"


def _patch_model_trace() -> None:
    """包装模型层/embedding/SP op（幂等；找不到模块则静默等下一轮轮询）。"""
    import torch
    import sys

    # (1) torch.ops.vllm 的 SP 两个 op：尽力替换 namespace 属性（只读包装）。
    try:
        ns = torch.ops.vllm
        for nm in ("maybe_pad_and_reduce", "maybe_all_gather_and_maybe_unpad"):
            op = getattr(ns, nm, None)
            if op is None or getattr(op, "_mock_pp_int_sp", False):
                continue

            def mk(op_, nm_, op):
                def w(x, *a, **k):
                    if nm_ == "maybe_pad_and_reduce":
                        _SP_CNT["mp"] += 1
                        if _SP_CNT["mp"] <= _MAX_SP:
                            try:
                                pre = int(x.shape[0])
                                r = op(x, *a, **k)
                                post = int(r.shape[0]) if r is not None and hasattr(r, "shape") else "?"
                                with open(_PROBE_LOG, "a") as f:
                                    f.write(
                                        f"SP reduce in_rows={pre} out_rows={post} "
                                        f"{_sp_env()} args={a} kwargs={k}\n"
                                    )
                                return r
                            except Exception as e:  # noqa: BLE001 - 只读包装，异常回落原 op
                                _log_err(f"SPWRAP_MP {type(e).__name__}: {e}")
                                return op(x, *a, **k)
                        return op(x, *a, **k)
                    if nm_ == "maybe_all_gather_and_maybe_unpad":
                        _SP_CNT["mg"] += 1
                        if _SP_CNT["mg"] <= _MAX_SP:
                            try:
                                pre = int(x.shape[0])
                                r = op(x, *a, **k)
                                post = int(r.shape[0]) if r is not None and hasattr(r, "shape") else "?"
                                with open(_PROBE_LOG, "a") as f:
                                    f.write(
                                        f"SP gather in_rows={pre} out_rows={post} "
                                        f"{_sp_env()} args={a} kwargs={k}\n"
                                    )
                                return r
                            except Exception as e:  # noqa: BLE001
                                _log_err(f"SPWRAP_MG {type(e).__name__}: {e}")
                                return op(x, *a, **k)
                        return op(x, *a, **k)
                    return op(x, *a, **k)

                return w

            w = mk(op, nm, op)
            w._mock_pp_int_sp = True  # type: ignore[attr-defined]
            setattr(ns, nm, w)
            _log_err(f"SPNS_OK {nm}")
    except Exception as exc:  # noqa: BLE001
        _log_err(f"SPNS_ERR {type(exc).__name__}: {exc}")

    # (2) 模型层：包装 DeepseekV2Model / DeepseekV2DecoderLayer / embedding 的 forward。
    mod = sys.modules.get("vllm.model_executor.models.deepseek_v2")
    if mod is None:
        return

    def _layer_wrap(cls):
        if id(cls) in _MODEL_TRACED:
            return
        fwd = getattr(cls, "forward", None)
        if fwd is None or getattr(fwd, "_mock_pp_int_layer", False):
            return

        def w(self, positions, hidden_states, residual=None, llama_4_scaling=None):
            _LAYER_CNT["v"] += 1
            do_log = _LAYER_CNT["v"] <= _MAX_LAYER

            def _nrows(t):
                if t is None:
                    return None
                # IntermediateTensors 无 .shape（PP 中间态语义），只记类型不崩
                if isinstance(t, torch.Tensor):
                    return int(t.shape[0])
                return f"<{type(t).__name__}>"

            try:
                idx = int(getattr(self, "layer_idx", None) if getattr(self, "layer_idx", None) is not None else -1)
            except Exception:  # noqa: BLE001
                idx = "?"
            pre_h = _nrows(hidden_states)
            pre_r = _nrows(residual)
            try:
                out = fwd(self, positions, hidden_states, residual, llama_4_scaling)
                if isinstance(out, tuple):
                    hs, res = out
                else:
                    hs, res = out, None
                post_h = _nrows(hs)
                post_r = _nrows(res)
                if do_log:
                    with open(_PROBE_LOG, "a") as f:
                        f.write(f"LAYER idx={idx} in_hs={pre_h} in_res={pre_r} "
                                f"out_hs={post_h} out_res={post_r}\n")
                return out
            except Exception:  # noqa: BLE001 - 崩溃现场如实透传
                raise

        w._mock_pp_int_layer = True  # type: ignore[attr-defined]
        cls.forward = w
        _MODEL_TRACED.add(id(cls))
        _log_err(f"TRACE_LAYER_OK {cls.__module__}.{cls.__name__}")

    for name in ("DeepseekV2Model", "DeepseekV2DecoderLayer"):
        cls = getattr(mod, name, None)
        if cls is not None:
            _layer_wrap(cls)

    # embedding 类：基类 + ascend 子类均包装（防 ascend 覆盖 forward）
    emb_mods = (
        ("vllm.model_executor.layers.vocab_parallel_embedding", "VocabParallelEmbedding"),
        ("vllm_ascend.ops.vocab_parallel_embedding", "AscendVocabParallelEmbedding"),
    )
    for mname, cname in emb_mods:
        em = sys.modules.get(mname)
        if em is None:
            continue
        eclass = getattr(em, cname, None)
        if eclass is None or id(eclass) in _MODEL_TRACED:
            continue
        efwd = getattr(eclass, "forward", None)
        if efwd is None or getattr(efwd, "_mock_pp_int_emb", False):
            continue

        def ew(self, input_):
            try:
                pre = int(input_.shape[0]) if hasattr(input_, "shape") else "?"
                out = efwd(self, input_)
                post = int(out.shape[0]) if out is not None and hasattr(out, "shape") else "?"
                with open(_PROBE_LOG, "a") as f:
                    f.write(f"EMBED in_rows={pre} out_rows={post}\n")
                return out
            except Exception:  # noqa: BLE001
                raise

        ew._mock_pp_int_emb = True  # type: ignore[attr-defined]
        eclass.forward = ew
        _MODEL_TRACED.add(id(eclass))
        _log_err(f"TRACE_EMBED_OK {mname}.{cname}")


def install() -> None:
    _log_err(
        f"PROBE_LOADED pid={_PID} env_pp_int="
        f"{int(_os.environ.get('MOCK_PP_INT_DEBUG', '0') == '1')} "
        f"sentinel={int(_os.path.exists(_os.path.join(_TMP_DIR, '.pp_int_probe_on')))}"
    )
    _patch_model_trace()
    if _scan_patch():
        return
    # ★常驻轮询：engine 直到 warmup 才 import model_runner_v1（首版 180s 窗口
    #   太早已超时）⟹ 用进程存续期内的低频率轮询（2s/次），任意时刻抓到即包装；
    #   探针是 daemon 线程，进程退出自动清理，不上赋值。
    try:
        import threading
        import time as _time

        def _wait() -> None:
            for _ in range(1500):  # 最长 50 分钟（覆盖整段 E2E + 编译期）
                _patch_model_trace()
                _scan_patch()
                _time.sleep(2)

        threading.Thread(target=_wait, daemon=True).start()
    except Exception as exc:  # noqa: BLE001
        _log_err(f"THREAD_ERR {type(exc).__name__}: {exc}")


install()
