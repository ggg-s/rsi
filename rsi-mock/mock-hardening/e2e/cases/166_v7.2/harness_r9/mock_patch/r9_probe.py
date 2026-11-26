"""R9 read-only probe.

Records the *form* of the KV-cache config at every production handoff and the
ledger numbers computed from each form. Never changes behaviour: it only wraps
callables / mutates nothing, and every observation is wrapped in try/except so
a probe error can never leak into vLLM.

Output: newline-delimited JSON at $R9_PROBE_OUT (default /work/logs/r9_probe.jsonl)
"""
import json
import os
import sys
import time
import traceback


def _out_path():
    return os.environ.get("R9_PROBE_OUT", "/work/logs/r9_probe.jsonl")


def _emit(rec):
    rec["_pid"] = os.getpid()
    rec["_ts"] = round(time.time(), 3)
    try:
        with open(_out_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _simple(v, depth=0):
    if isinstance(v, (int, float, bool, str)) or v is None:
        return v
    if depth >= 1:
        return "<%s>" % type(v).__name__
    if isinstance(v, dict):
        return {str(k): _simple(x, depth + 1) for k, x in list(v.items())[:8]}
    if isinstance(v, (list, tuple)):
        return [_simple(x, depth + 1) for x in list(v)[:6]]
    return "<%s>" % type(v).__name__


def _spec(spec):
    if spec is None:
        return None
    d = {"cls": type(spec).__name__, "mod": type(spec).__module__}
    for attr in ("block_size", "page_size_bytes", "compress_ratio",
                 "sliding_window", "model_version", "num_layer_tuples"):
        try:
            if hasattr(spec, attr):
                d[attr] = _simple(getattr(spec, attr))
        except Exception:
            d[attr] = "<err>"
    nested = getattr(spec, "kv_cache_specs", None)
    if isinstance(nested, dict):
        # This is the raw `UniformTypeKVCacheSpecs` wrapper.
        d["FORM"] = "raw_wrapper"
        d["wrapper_n_layers"] = len(nested)
        try:
            types = {}
            for val in nested.values():
                types[type(val).__name__] = types.get(type(val).__name__, 0) + 1
            d["wrapper_layer_types"] = types
            d["wrapper_page_sizes"] = sorted(
                {getattr(v, "page_size_bytes", None) for v in nested.values()})
            d["wrapper_compress_ratios"] = sorted(
                {getattr(v, "compress_ratio", None) for v in nested.values()})
        except Exception:
            pass
        first = next(iter(nested.values()), None)
        if first is not None:
            d["wrapper_first_layer_spec"] = _spec(first)
    else:
        d["FORM"] = "flat_spec"
    return d


def _cfg(cfg):
    if cfg is None:
        return None
    groups = list(getattr(cfg, "kv_cache_groups", []) or [])
    tensors = list(getattr(cfg, "kv_cache_tensors", []) or [])
    n_wrapper = 0
    out_groups = []
    for grp in groups[:10]:
        spec = getattr(grp, "kv_cache_spec", None)
        sd = _spec(spec)
        if sd and sd.get("FORM") == "raw_wrapper":
            n_wrapper += 1
        out_groups.append({
            "n_layers": len(getattr(grp, "layer_names", []) or []),
            "spec": sd,
        })
    return {
        "num_blocks": getattr(cfg, "num_blocks", None),
        "n_kv_cache_tensors": len(tensors),
        "tensor_sizes": [getattr(t, "size", None) for t in tensors[:10]],
        "n_groups": len(groups),
        "n_wrapper_groups": n_wrapper,
        "groups": out_groups,
    }


class _Installer:
    def __init__(self):
        self.targets = {}
        self.errors = []

    # ---- wrapping helpers ------------------------------------------------
    def wrap_fn(self, mod, name, pre, post=None):
        fn = getattr(mod, name, None)
        if fn is None:
            self.errors.append("%s.%s missing" % (mod.__name__, name))
            return
        if getattr(fn, "__r9_wrapped__", False):
            return

        def wrapper(*a, **k):
            rec = {}
            try:
                rec = pre(a, k) or {}
                rec["caller"] = "?"
            except Exception as exc:
                rec = {"pre_err": repr(exc)}
            try:
                res = fn(*a, **k)
            except Exception as exc:
                try:
                    _emit(dict(rec, event=name + ".raise", exc=repr(exc)))
                except Exception:
                    pass
                raise
            try:
                extra = post(a, k, res) if post else {}
                rec.update({"event": name + ".ok", "result": _simple(res)})
                rec.update(extra or {})
                _emit(rec)
            except Exception as exc:
                _emit({"event": "post_err", "fn": name, "err": repr(exc)})
            return res

        wrapper.__r9_wrapped__ = True
        setattr(mod, name, wrapper)

    def wrap_method(self, cls, name, pre, post=None):
        fn = getattr(cls, name, None)
        if fn is None:
            self.errors.append("%s.%s missing" % (cls.__name__, name))
            return
        if getattr(fn, "__r9_wrapped__", False):
            return

        def wrapper(self_, *a, **k):
            rec = {}
            try:
                rec = pre(self_, a, k) or {}
            except Exception as exc:
                rec = {"pre_err": repr(exc)}
            try:
                res = fn(self_, *a, **k)
            except Exception as exc:
                try:
                    _emit(dict(rec, event=cls.__name__ + "." + name + ".raise",
                               exc=repr(exc)))
                except Exception:
                    pass
                raise
            try:
                extra = post(self_, a, k, res) if post else {}
                rec.update({"event": cls.__name__ + "." + name + ".ok"})
                rec.update(extra or {})
                _emit(rec)
            except Exception as exc:
                _emit({"event": "post_err", "fn": cls.__name__ + "." + name,
                       "err": repr(exc)})
            return res

        wrapper.__r9_wrapped__ = True
        setattr(cls, name, wrapper)

    # ---- per-module patchers --------------------------------------------
    def patch_kvutils(self, mod):
        def pre_cap(a, k):
            cfg = a[1] if len(a) > 1 else k.get("kv_cache_config")
            vc = a[0] if a else k.get("vllm_config")
            return {
                "config": _cfg(cfg),
                "max_model_len": getattr(
                    getattr(vc, "model_config", None), "max_model_len", None),
            }

        self.wrap_fn(mod, "get_kv_cache_capacity", pre_cap)

        def pre_sched(a, k):
            cfg = a[0] if a else k.get("kv_cache_config")
            return {"in_config": _cfg(cfg)}

        def post_sched(a, k, res):
            return {"out_config": _cfg(res)}

        self.wrap_fn(mod, "generate_scheduler_kv_cache_config",
                     pre_sched, post_sched)

        def pre_mc(a, k):
            cfg = a[1] if len(a) > 1 else k.get("kv_cache_config")
            return {"config": _cfg(cfg)}

        self.wrap_fn(mod, "get_max_concurrency_for_kv_cache_config", pre_mc)

    def patch_engine_core(self, mod):
        cls = getattr(mod, "EngineCore", None)
        if cls is None:
            self.errors.append("EngineCore missing")
            return

        def pre(self_, a, k):
            return {}

        def post(self_, a, k, res):
            cc = getattr(getattr(self_, "vllm_config", None), "cache_config", None)
            return {"cache_config_after_flattened_path": {
                "kv_cache_size_tokens": getattr(cc, "kv_cache_size_tokens", "<absent>"),
                "kv_cache_max_concurrency": getattr(
                    cc, "kv_cache_max_concurrency", "<absent>"),
                "block_size": getattr(cc, "block_size", None),
            }}

        self.wrap_method(cls, "_initialize_kv_caches", pre, post)

    def patch_offload_manager(self, mod):
        cls = getattr(mod, "SimpleCPUOffloadScheduler", None)
        if cls is None:
            self.errors.append("SimpleCPUOffloadScheduler missing")
            return

        def pre(self_, a, k):
            cfg = a[1] if len(a) > 1 else k.get("kv_cache_config")
            return {"gpu_config_seen_by_scheduler": _cfg(cfg)}

        def post(self_, a, k, res):
            pool = getattr(self_, "_gpu_block_pool", None)
            return {"scheduler_attrs": {
                "scheduler_block_size": getattr(self_, "block_size", None),
                "hash_block_size": getattr(self_, "hash_block_size", None),
                "fa_block_size": getattr(self_, "fa_block_size", None),
                "fa_gidx": getattr(self_, "fa_gidx", None),
                "num_cpu_blocks": getattr(self_, "num_cpu_blocks", None),
                "cp_world_size": getattr(self_, "cp_world_size", None),
                "cpu_coordinator": type(getattr(self_, "cpu_coordinator", None)).__name__,
                "gpu_block_pool": type(pool).__name__,
                "gpu_pool_num_blocks": getattr(pool, "num_blocks", None),
                "cpu_config": _cfg(getattr(self_, "cpu_kv_cache_config", None)),
            }}

        self.wrap_method(cls, "__init__", pre, post)

    def patch_offload_worker(self, mod):
        cls = getattr(mod, "SimpleCPUOffloadWorker", None)
        if cls is None:
            self.errors.append("SimpleCPUOffloadWorker missing")
            return
        self._patch_worker_class(cls)
        # Ascend overrides register_kv_caches/__init__ in a subclass; patch it too.
        asc = getattr(mod, "SimpleCPUOffloadNPUWorker", None)
        if asc is not None:
            self._patch_worker_class(asc)

    def patch_ascend_offload_worker(self, mod):
        cls = getattr(mod, "SimpleCPUOffloadNPUWorker", None)
        if cls is None:
            self.errors.append("SimpleCPUOffloadNPUWorker missing")
            return
        self._patch_worker_class(cls)

    def _patch_worker_class(self, cls):
        def pre_init(self_, a, k):
            cfg = a[1] if len(a) > 1 else k.get("kv_cache_config")
            return {"worker_config_seen_by_worker": _cfg(cfg)}

        self.wrap_method(cls, "__init__", pre_init)

        def pre_reg(self_, a, k):
            kv = a[0] if a else k.get("kv_caches")
            types = {}
            n = 0
            if isinstance(kv, dict):
                for val in kv.values():
                    n += 1
                    types[type(val).__name__] = types.get(type(val).__name__, 0) + 1
            return {
                "n_kv_cache_entries": n,
                "value_types": types,
                "kv_cache_config_num_blocks": getattr(
                    getattr(self_, "kv_cache_config", None), "num_blocks", None),
            }

        def post_reg(self_, a, k, res):
            gpu = getattr(self_, "gpu_kv_caches", {}) or {}
            return {"worker_attrs": {
                "num_cpu_blocks": getattr(self_, "num_cpu_blocks", None),
                "num_gpu_caches_unique": len(gpu),
                "cpu_capacity_bytes": getattr(self_, "cpu_capacity_bytes", None),
            }}

        self.wrap_method(cls, "register_kv_caches", pre_reg, post_reg)

    def patch_npu_worker(self, mod):
        cls = getattr(mod, "NPUWorker", None)
        if cls is None:
            self.errors.append("NPUWorker missing")
            return

        def pre(self_, a, k):
            cfg = a[0] if a else k.get("kv_cache_config")
            return {"npu_worker_config": _cfg(cfg)}

        self.wrap_method(cls, "initialize_from_config", pre)

    def patch_npu_runner(self, mod):
        cls = getattr(mod, "NPUModelRunner", None)
        if cls is None:
            self.errors.append("NPUModelRunner missing")
            return

        def pre(self_, a, k):
            cfg = a[0] if a else k.get("kv_cache_config")
            return {"npu_runner_config": _cfg(cfg)}

        self.wrap_method(cls, "initialize_kv_cache", pre)

    def patch_base_worker(self, mod):
        cls = getattr(mod, "Worker", None)
        if cls is None:
            return

        def pre(self_, a, k):
            cfg = a[0] if a else k.get("kv_cache_config")
            return {"base_worker_config": _cfg(cfg)}

        self.wrap_method(cls, "initialize_from_config", pre)


def _install():
    inst = _Installer()
    inst.targets = {
        "vllm.v1.core.kv_cache_utils": inst.patch_kvutils,
        "vllm.v1.engine.core": inst.patch_engine_core,
        "vllm.v1.simple_kv_offload.manager": inst.patch_offload_manager,
        "vllm.v1.simple_kv_offload.worker": inst.patch_offload_worker,
        "vllm.v1.worker.gpu_worker": inst.patch_base_worker,
        "vllm_ascend.simple_kv_offload.worker": inst.patch_ascend_offload_worker,
        "vllm_ascend.worker.worker": inst.patch_npu_worker,
        "vllm_ascend.worker.model_runner_v1": inst.patch_npu_runner,
    }
    pending = set(inst.targets)

    class _LoaderProxy:
        def __init__(self, loader, hook, name):
            self._loader = loader
            self._hook = hook
            self._name = name

        def create_module(self, spec):
            return self._loader.create_module(spec)

        def exec_module(self, module):
            self._loader.exec_module(module)
            try:
                self._hook(module)
                _emit({"event": "module_patched", "module": self._name,
                       "module_file": getattr(module, "__file__", None),
                       "errors": inst.errors[-3:]})
            except Exception as exc:
                _emit({"event": "module_patch_err", "module": self._name,
                       "err": repr(exc), "tb": traceback.format_exc()[-1200:]})

        def __getattr__(self, name):
            return getattr(self._loader, name)

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in inst.targets:
                return None
            real = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                try:
                    real = finder.find_spec(fullname, path, target)
                except Exception:
                    real = None
                if real is not None:
                    break
            if real is None or real.loader is None:
                return None
            real.loader = _LoaderProxy(real.loader, inst.targets[fullname], fullname)
            return real

    # If any target is already imported (unlikely at sitecustomize time) patch now.
    for name in list(pending):
        if name in sys.modules:
            try:
                inst.targets[name](sys.modules[name])
                pending.discard(name)
            except Exception:
                pass
    sys.meta_path.insert(0, _Finder())
    _emit({"event": "probe_installed", "pending_modules": sorted(pending),
           "exe": sys.executable, "argv": sys.argv[:8]})


_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    try:
        _install()
    except Exception as exc:
        _emit({"event": "install_error", "err": repr(exc),
               "tb": traceback.format_exc()[-1500:]})
