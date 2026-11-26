"""C48 audit case: CPU<->HBM KV offload flush/barrier window (L2, CPU-only).

Object      : vllm_ascend.simple_kv_offload.worker.SimpleCPUOffloadNPUWorker
              + vllm_ascend.simple_kv_offload.copy_backend.NPUDmaCopyBackend
Real code   : worker bookkeeping, backend submission queue, event lists, hwm,
              metadata binding, get_finished / handle_preemptions / flush / poll
Leaf replaced: device copy (`copy_blocks`) and device streams/events.
"""
import os, sys, json, types, threading, time, traceback, contextlib

sys.path.insert(0, "/pkg/mock-hardening")
sys.path.insert(0, "/pkg/mock-runtime/mock_packages")

from mock_bootstrap import install as mock_install
mock_install(strict=False)

import torch
import vllm, vllm_ascend
import vllm_ascend.simple_kv_offload.copy_backend as cb
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
from vllm_ascend.simple_kv_offload.worker import SimpleCPUOffloadNPUWorker
from vllm_ascend.simple_kv_offload.copy_backend import NPUDmaCopyBackend

R = {"env": {}, "cases": {}, "matrix_render": "", "matrix_cov": {},
     "barriers": [], "barriers_detail": {}, "conservation_render": "",
     "conservation": [], "order": {}, "verdict": {}}
try:
    from hardening.audit import apply_platform_patch, env_witness
    R["env"]["platform_patch"] = apply_platform_patch()
    R["env"]["witness"] = env_witness()
except Exception as _e:
    R["env"]["witness_err"] = repr(_e)
R["env"].update({"vllm_file": vllm.__file__, "vllm_ascend_file": vllm_ascend.__file__,
                 "torch": torch.__version__})

# ---------------------------------------------------------------- fake device leaf
class Leaf:
    def __init__(self, gate=False):
        self.gate = gate
        self.entered = threading.Event()
        self.release = threading.Event()
        self.done = threading.Event()
        self.started = 0
        self.finished = 0
        self.lock = threading.Lock()
        if not gate:
            self.release.set()

    def copy(self, src, dst, params):
        with self.lock:
            self.started += 1
        self.entered.set()
        self.release.wait(10.0)
        with self.lock:
            self.finished += 1
        self.done.set()
        return None

class FakeStream:
    def wait_event(self, ev):
        pass

class FakeEvent:
    def __init__(self):
        self._done = None
    def record(self, stream):
        lf = _CURRENT_LEAF[0]
        self._done = lf.done if lf is not None else None
    def query(self):
        return bool(self._done is None or self._done.is_set())
    def synchronize(self):
        if self._done is not None:
            self._done.wait(10.0)

_CURRENT_LEAF = [None]
_DEFAULT_STREAM = FakeStream()

class FakeNPU:
    Event = FakeEvent
    Stream = FakeStream
    @staticmethod
    def current_stream(device=None):
        return _DEFAULT_STREAM
    @staticmethod
    def set_device(d):
        pass
    @staticmethod
    def stream(s):
        @contextlib.contextmanager
        def _cm():
            yield
        return _cm()
    @staticmethod
    def synchronize(device=None):
        pass

torch.npu = FakeNPU

# ---------------------------------------------------------------- helpers
def make_worker(num_blocks=16, register=True):
    vc = types.SimpleNamespace()
    vc.parallel_config = types.SimpleNamespace(world_size=1, rank=0, pp_size=1, tp_size=1)
    vc.cache_config = types.SimpleNamespace(block_size=16, cache_dtype="auto")
    vc.model_config = types.SimpleNamespace(dtype=torch.float16)
    kvcfg = types.SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=[])
    w = SimpleCPUOffloadNPUWorker(vc, kvcfg, 1 << 20)
    if register:
        w.register_kv_caches({"k": torch.zeros(num_blocks, 16, dtype=torch.float16)})
    return w

def install_leaf(leaf):
    _CURRENT_LEAF[0] = leaf
    def _copy(src, dst, params):
        return leaf.copy(src, dst, params)
    cb.copy_blocks = _copy

def make_meta(gpu=1, cpu=2, event=0, req="r0", need_flush=True,
              store_gpu=None, store_cpu=None, store_event=-1):
    return SimpleCPUOffloadMetadata(
        load_gpu_blocks=[gpu], load_cpu_blocks=[cpu], load_event=event,
        load_event_to_reqs={event: [req]} if event >= 0 else {},
        store_gpu_blocks=store_gpu or [], store_cpu_blocks=store_cpu or [],
        store_event=store_event, need_flush=need_flush,
    )

def launch_load(w, leaf, event_idx=0, gpu=1, cpu=2):
    w.bind_connector_metadata(make_meta(gpu=gpu, cpu=cpu, event=event_idx))
    w.get_finished(set())
    if not leaf.entered.wait(3.0):
        raise RuntimeError("copy leaf never entered")

# ================================================================ CASE 1: gap (actual)
def case_gap():
    leaf = Leaf(gate=True); install_leaf(leaf)
    w = make_worker()
    launch_load(w, leaf, 0)
    t0 = time.monotonic()
    w.handle_preemptions(make_meta(need_flush=True))
    dt = time.monotonic() - t0
    res = {
        "flush_returned_ms": round(dt * 1000.0, 2),
        "copy_started": leaf.started,
        "copy_finished_at_flush_return": leaf.finished,
        "registered_events_at_flush_return": len(w._load_events),
        "load_hwm_at_flush_return": w._load_hwm,
    }
    leaf.release.set(); leaf.done.wait(3.0)
    for _ in range(100):
        if len(w._load_events):
            break
        time.sleep(0.01)
    res["event_registered_after_release"] = len(w._load_events)
    res["copy_finished_after_release"] = leaf.finished
    res["VULNERABLE"] = (res["copy_finished_at_flush_return"] == 0 and res["registered_events_at_flush_return"] == 0)
    for _ in range(100):
        if w._poll_stream_events(False) > 0:
            break
        time.sleep(0.01)
    res["load_hwm_after_poll"] = w._load_hwm
    w._backend.shutdown()
    return res

# ================================================================ CASE 2: control (drain+flush)
def case_control():
    leaf = Leaf(gate=True); install_leaf(leaf)
    w = make_worker()
    launch_load(w, leaf, 0)
    threading.Timer(0.25, leaf.release.set).start()
    t0 = time.monotonic()
    w._backend.drain_submissions()
    w._flush_and_sync_all()
    dt = time.monotonic() - t0
    res = {
        "drain_then_flush_ms": round(dt * 1000.0, 2),
        "waited_for_copy": dt >= 0.20,
        "copy_finished_at_flush_return": leaf.finished,
        "load_hwm_at_flush_return": w._load_hwm,
        "SAFE_CONTROL": leaf.finished == 1 and w._load_hwm == 0,
    }
    w._backend.shutdown()
    return res

# ================================================================ CASE 3: FlushWindowProbe per surface
def _probe_surface(name, flush_fn):
    from hardening.audit import FlushWindowProbe
    leaf = Leaf(gate=True); install_leaf(leaf)
    w = make_worker()
    def submit():
        launch_load(w, leaf, 0)
    def register():
        leaf.release.set(); leaf.done.wait(3.0)
        for _ in range(100):
            if len(w._load_events):
                return True
            time.sleep(0.01)
        return False
    def synced():
        return leaf.finished
    res = FlushWindowProbe(submit=submit, register=register,
                           flush=lambda: flush_fn(w), synced=synced).run()
    out = {"surface": name,
           "unsubmitted_ok": res.unsubmitted_ok,
           "submitted_unregistered_synced": res.submitted_unregistered_synced,
           "registered_synced": res.registered_synced,
           "completed_synced": res.completed_synced,
           "window_gap": res.window_gap, "verdict": res.verdict}
    w._backend.shutdown()
    return out

def case_flush_window():
    return {
        "_flush_and_sync_all": _probe_surface("_flush_and_sync_all", lambda w: w._flush_and_sync_all()),
        "wait_for_save": _probe_surface("wait_for_save", lambda w: w.wait_for_save()),
        "drain_submissions(control)": _probe_surface(
            "drain_submissions(control)", lambda w: w._backend.drain_submissions()),
    }

# ================================================================ CASE 4: lost-event stress
def case_lost_events(n=120):
    leaf = Leaf(gate=False); install_leaf(leaf)
    w = make_worker(num_blocks=512)
    for i in range(n):
        w.bind_connector_metadata(make_meta(event=i, gpu=i % 500, cpu=(i + 1) % 500))
        w.get_finished(set())
        w._flush_and_sync_all()
    for _ in range(500):
        if leaf.finished >= leaf.started:
            break
        time.sleep(0.01)
    time.sleep(0.05)
    w._poll_stream_events(False)
    accounted = (w._load_hwm + 1) + len(w._load_events)
    res = {
        "submitted": n, "leaf_started": leaf.started, "leaf_finished": leaf.finished,
        "load_hwm": w._load_hwm, "events_left": len(w._load_events),
        "accounted_event_indices": accounted,
        "lost_event_indices": max(0, n - accounted),
        "EVENT_LOST": max(0, n - accounted) > 0,
    }
    w._backend.shutdown()
    return res

# ================================================================ CASE 5: call order
def case_call_order():
    from hardening.audit import CallOrderWitness
    leaf = Leaf(gate=False); install_leaf(leaf)
    w = make_worker()
    wit = CallOrderWitness("get_finished")
    orig_launch = w._backend.launch_copy
    orig_poll = w._poll_stream_events
    def launch(*a, **k):
        is_store = k.get("is_store", a[3] if len(a) > 3 else False)
        wit.note("store_copy" if is_store else "load_copy")
        return orig_launch(*a, **k)
    def poll(*a, **k):
        wit.note("poll")
        return orig_poll(*a, **k)
    w._backend.launch_copy = launch
    w._poll_stream_events = poll
    w.bind_connector_metadata(make_meta(gpu=1, cpu=2, event=0,
                                        store_gpu=[3], store_cpu=[4], store_event=1))
    w.get_finished(set())
    time.sleep(0.15)
    out = {"events": wit.events, "source_order_table": ["load_copy", "store_copy", "poll"]}
    try:
        wit.assert_order("load_copy", "store_copy")
        wit.assert_order("store_copy", "poll")
        out["ORDER_MATCHES_SOURCE"] = True
    except AssertionError as e:
        out["ORDER_MATCHES_SOURCE"] = False; out["order_err"] = str(e)
    w._backend.shutdown()
    return out

# ================================================================ tables
def tables(gap_res, ctrl_res, lost_res, fw_res):
    from hardening.audit import (public_lifecycle, granularity_vertices,
                                 barrier_surfaces, PhaseMatrix, ConservationProbe)
    w = make_worker()
    phases = public_lifecycle(w)
    verts = granularity_vertices(16, (1, 2, 3))
    pm = PhaseMatrix(phases=phases, vertices=verts)
    for v in verts:
        nb = max(2, (v + 15) // 16 + 1)
        ww = make_worker(num_blocks=nb, register=False)
        for ph in phases:
            try:
                if ph == "register_kv_caches":
                    ww.register_kv_caches({"k": torch.zeros(nb, 16, dtype=torch.float16)})
                elif ph == "bind_connector_metadata":
                    ww.bind_connector_metadata(make_meta(gpu=0, cpu=min(1, nb - 1),
                                                         event=0, need_flush=True))
                elif ph == "start_load_kv":
                    ww.start_load_kv()
                elif ph == "get_finished":
                    ww.get_finished(set())
                elif ph == "handle_preemptions":
                    ww.handle_preemptions(make_meta(gpu=0, cpu=min(1, nb - 1),
                                                    event=0, need_flush=False))
                elif ph == "wait_for_save":
                    ww.wait_for_save()
                elif ph == "build_connector_worker_meta":
                    ww.build_connector_worker_meta()
                elif ph == "clear_connector_metadata":
                    ww.clear_connector_metadata()
                else:
                    raise RuntimeError("no driver for public phase " + ph)
                pm.mark(ph, v, "driver", "lifecycle_driver")
            except Exception as e:
                pm.na(ph, v, "public phase not executable at this vertex: " + repr(e), 0)
        ww._backend.shutdown()
    R["phases"] = phases; R["vertices"] = verts
    R["matrix_render"] = pm.render(); R["matrix_cov"] = pm.coverage()
    try:
        pm.assert_complete(); R["matrix_complete"] = True
    except AssertionError as e:
        R["matrix_complete"] = False; R["matrix_unexplained"] = str(e)

    R["barriers"] = sorted(set(barrier_surfaces([w, w._backend])) | {
        "SimpleCPUOffloadNPUWorker._flush_and_sync_all",
        "SimpleCPUOffloadNPUWorker._poll_stream_events",
        "NPUDmaCopyBackend.drain_submissions",
        "NPUDmaCopyBackend.shutdown"})
    R["barriers_detail"] = {
        "get_finished": "EXEC; launch + poll only, does not wait for queued copies",
        "wait_for_save": "EXEC; body is `pass` (declared barrier, no synchronization)",
        "_flush_and_sync_all": "EXEC; iterates+clears _load_events/_store_events; no drain_submissions, no event_lock",
        "_poll_stream_events": "EXEC; pops completed head events only",
        "drain_submissions": "DEFINED-BUT-NEVER-CALLED (0 call sites in workspace)",
        "shutdown": "EXEC; enqueues None, join(5s); unaccounted events dropped",
    }

    cp = ConservationProbe()
    cp.law("flush_barrier: completed_copies_at_flush_return == submitted_copies",
           gap_res.get("copy_finished_at_flush_return"), gap_res.get("copy_started"),
           phase="handle_preemptions",
           explanation="DEFECT: flush is not a submission barrier")
    cp.law("control(drain+flush): completed_copies_at_flush_return == submitted_copies",
           ctrl_res.get("copy_finished_at_flush_return"), 1,
           phase="handle_preemptions(control)")
    cp.law("event accounting: submitted == acknowledged + published_pending",
           lost_res.get("accounted_event_indices"), lost_res.get("submitted"),
           phase="flush x submit stress",
           explanation=("DEFECT: events dropped by clear() without synchronize"
                        if lost_res.get("EVENT_LOST") else ""))
    cp.law("flush window state2(_flush_and_sync_all): submit-but-unregistered must be synced", fw_res["_flush_and_sync_all"].get("submitted_unregistered_synced"), 1,
           phase="FlushWindowProbe(state2)",
           explanation="DEFECT: submitted-but-unregistered state is not flushed")
    R["conservation_render"] = cp.render()
    R["conservation"] = [{"law": r.name, "phase": r.phase, "observed": r.observed,
                          "expected": r.expected, "holds": r.holds,
                          "explanation": r.explanation} for r in cp.records]
    w._backend.shutdown()

case_gap_result = {}
try:
    case_gap_result = case_gap(); R["cases"]["gap_actual"] = case_gap_result
    R["cases"]["control_drain"] = case_control()
    R["cases"]["flush_window"] = case_flush_window()
    R["cases"]["lost_events"] = case_lost_events()
    R["cases"]["call_order"] = case_call_order()
    tables(case_gap_result, R["cases"]["control_drain"], R["cases"]["lost_events"],
           R["cases"]["flush_window"])
    R["verdict"] = {
        "flush_window_gap": "CONFIRMED" if case_gap_result.get("VULNERABLE") else "REFUTED",
        "control_safe": R["cases"]["control_drain"].get("SAFE_CONTROL"),
        "event_loss": "CONFIRMED" if R["cases"]["lost_events"].get("EVENT_LOST") else "not-observed",
        "call_order": R["cases"]["call_order"].get("ORDER_MATCHES_SOURCE"),
    }
except Exception as e:
    R["fatal"] = repr(e) + "\n" + traceback.format_exc()

print("=====RESULT=====")
print(json.dumps(R, indent=2, default=str))
