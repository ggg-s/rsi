"""Summarise R9 observations from the probe jsonl, serve log and /metrics.

Usage: analyze_r9.py <ITER_TAG> [ROOT]
ROOT defaults to /root/blind_v7/holdout_r9
"""
import json
import os
import re
import sys

ITER = sys.argv[1] if len(sys.argv) > 1 else "I1"
ROOT = sys.argv[2] if len(sys.argv) > 2 else "/root/blind_v7/holdout_r9"
LOGS = os.path.join(ROOT, "logs")

CAPACITY_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
MAXCONC_RE = re.compile(
    r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")


def fmt_cfg(cfg):
    if not cfg:
        return "None"
    return ("num_blocks=%s n_tensors=%s n_groups=%s n_wrapper_groups=%s"
            % (cfg.get("num_blocks"), cfg.get("n_kv_cache_tensors"),
               cfg.get("n_groups"), cfg.get("n_wrapper_groups")))


def fmt_groups(cfg):
    if not cfg:
        return []
    rows = []
    for idx, grp in enumerate(cfg.get("groups") or []):
        spec = grp.get("spec") or {}
        rows.append("  G%d n_layers=%s FORM=%s cls=%s page=%s bs=%s cr=%s"
                    % (idx, grp.get("n_layers"), spec.get("FORM"),
                       spec.get("cls"), spec.get("page_size_bytes"),
                       spec.get("block_size"), spec.get("compress_ratio")))
    return rows


def main():
    events = []
    probe = os.path.join(LOGS, "r9_probe.jsonl")
    if os.path.exists(probe):
        with open(probe, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
    print("== probe events ==")
    for ev in events:
        name = ev.get("event", "?")
        if name in ("probe_installed", "module_patched"):
            print(" ", name, ev.get("module", ""), ev.get("pending_modules", ""))
        elif name == "get_kv_cache_capacity.ok":
            cfg = ev.get("config") or {}
            print("  capacity form=%s %s result=%s"
                  % ("RAW_WRAPPER" if cfg.get("n_wrapper_groups") else "FLAT",
                     fmt_cfg(cfg), ev.get("result")))
        elif name == "get_max_concurrency_for_kv_cache_config.ok":
            cfg = ev.get("config") or {}
            print("  maxconc form=%s %s result=%s"
                  % ("RAW_WRAPPER" if cfg.get("n_wrapper_groups") else "FLAT",
                     fmt_cfg(cfg), ev.get("result")))
        elif name == "generate_scheduler_kv_cache_config.ok":
            print("  generate_scheduler in: %s" % fmt_cfg(ev.get("in_config")))
            print("  generate_scheduler out: %s" % fmt_cfg(ev.get("out_config")))
            for row in fmt_groups(ev.get("out_config")):
                print(row)
        elif name == "SimpleCPUOffloadScheduler.__init__.ok":
            print("  offload_scheduler gpu_config: %s"
                  % fmt_cfg(ev.get("gpu_config_seen_by_scheduler")))
            for row in fmt_groups(ev.get("gpu_config_seen_by_scheduler")):
                print(row)
            print("  offload_scheduler attrs: %s" % json.dumps(ev.get("scheduler_attrs")))
        elif name == "SimpleCPUOffloadWorker.register_kv_caches.ok":
            print("  offload_worker entries=%s types=%s cfg_num_blocks=%s"
                  % (ev.get("n_kv_cache_entries"), ev.get("value_types"),
                     ev.get("kv_cache_config_num_blocks")))
            print("  offload_worker attrs: %s" % json.dumps(ev.get("worker_attrs")))
        elif name == "EngineCore._initialize_kv_caches.ok":
            print("  engine_cache_config(flat path): %s"
                  % json.dumps(ev.get("cache_config_after_flattened_path")))
        elif name and ("raise" in name or "err" in name):
            print("  !!", name, ev.get("exc") or ev.get("err"))
    print("== serve log capacity lines (raw-wrapper path) ==")
    serve = os.path.join(LOGS, "serve_%s.log" % ITER)
    if not os.path.exists(serve):
        serve = os.path.join(LOGS, serve_log_name())
    raw_tokens = raw_conc = None
    if os.path.exists(serve):
        with open(serve, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = CAPACITY_RE.search(line)
                if m:
                    raw_tokens = m.group(1).replace(",", "")
                    print("  ", line.strip()[-220:])
                m = MAXCONC_RE.search(line)
                if m:
                    raw_conc = (m.group(1).replace(",", ""), m.group(2))
                    print("  ", line.strip()[-220:])
    else:
        print("  (serve log missing)")
    print("== /metrics cache_config_info (flattened path) ==")
    metric_tokens = metric_conc = None
    for candidate in ("metrics_after_%s.txt" % ITER, "metrics_%s.txt" % ITER):
        path = os.path.join(LOGS, candidate)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("vllm:cache_config_info"):
                    tok = re.search(r'kv_cache_size_tokens="?([\d]+)"?', line)
                    con = re.search(r'kv_cache_max_concurrency="?([\d.]+)"?', line)
                    if tok:
                        metric_tokens = tok.group(1)
                    if con:
                        metric_conc = con.group(1)
                    print("  ", line.strip()[:500])
        break
    print("== driver ==")
    drv = os.path.join(LOGS, "driver_%s.jsonl" % ITER)
    driver_ok = None
    if os.path.exists(drv):
        with open(drv, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read().strip()
        try:
            data = json.loads(txt)
            driver_ok = [s.get("http") for s in data.get("steps", [])]
            print("  http codes:", driver_ok)
            for step in data.get("steps", []):
                print("   ", step.get("name"), step.get("http"),
                      "secs=", step.get("secs"), "usage=", step.get("usage"))
        except Exception as exc:
            print("  driver output unparsable:", repr(exc), txt[:200])
    print("== verdict inputs ==")
    print(json.dumps({
        "iter": ITER,
        "raw_log_kv_cache_size_tokens": raw_tokens,
        "raw_log_max_concurrency": raw_conc,
        "metric_kv_cache_size_tokens": metric_tokens,
        "metric_kv_cache_max_concurrency": metric_conc,
        "driver_http": driver_ok,
    }, indent=2))


def serve_log_name():
    return "serve.log"


main()
