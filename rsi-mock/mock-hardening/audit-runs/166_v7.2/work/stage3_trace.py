"""Stage-3 exploratory trace + matrix measurement (store / finish / preempt)."""

from __future__ import annotations

import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from storedrv import StoreDriver, GROUPS, log  # noqa: E402


def plan_steps(P, total, chunk=8192, dec=4, spec=3):
    steps = []
    rem = P
    while rem > 0:
        n = min(chunk, rem)
        rem -= n
        steps.append(("prefill", n, 0))
    gen = total - P
    while gen > 0:
        n = min(dec, gen)
        gen -= n
        steps.append(("decode", n, spec if gen > 0 else 0))
    return steps


def run_case(name, P, total, *, chunk=8192, dec=4, spec=3,
             ratio_aware=False, num_gpu=1024, num_cpu=512, trace=False,
             flush_before_finish=False):
    d = StoreDriver(num_gpu=num_gpu, num_cpu=num_cpu,
                    ratio_aware_gblock=ratio_aware)
    rec = {"name": name, "P": P, "total": total, "chunk": chunk, "dec": dec,
           "spec": spec, "ratio_aware": ratio_aware, "steps": []}
    try:
        req = d.new_request(P)
        for kind, n, ph in plan_steps(P, total, chunk, dec, spec):
            r = d.step(req, n, placeholders=ph)
            if trace:
                gs = ["%d/%d/%d" % (x["n"], x["nulls"], x["hashed"])
                      for x in r["gpu"]]
                log("  step%-3d %-7s n=%-4d computed=%-5d scan=%-3d "
                    "gpu(n/null/hash)=%s cpu_ins=%d pend=%d"
                    % (r["step"], kind, n, r["computed_after"],
                       r["scan_store_blocks"], " ".join(gs),
                       r["cpu"]["inserted"], r["pending_events"]))
            rec["steps"].append({"kind": kind, "n": n, "ph": ph,
                                 "computed": r["computed_after"],
                                 "scan": r["scan_store_blocks"],
                                 "gpu": r["gpu"], "cpu_inserted":
                                 r["cpu"]["inserted"]})
        fl = None
        if flush_before_finish:
            fl = d.flush_scan(req)
        rec["flush_scan_blocks"] = fl
        gpu_ids = d._ids(req.request_id)
        gpush = d._group_stats(req)
        fin = d.finish(req)
        loops = d.pump()
        fin2 = {"pending_after_pump": bool(d.sched._store_event_to_blocks),
                "loops": loops}
        cpu = d.cpu_stats()
        led, led_total = d.ledger_groups()
        gstat = []
        for g, gl in enumerate(gpu_ids or []):
            q = d.pages[g]
            full = total // q
            hashed = sum(1 for b in gl
                         if d.sched._gpu_block_pool.blocks[b].block_hash is not None)
            gstat.append({"g": g, "q": q, "gpu_blocks": len(gl),
                          "gpu_hashed": hashed, "token_full_pages": full,
                          "stored_cpu": cpu["per_group_hashed"][g],
                          "stored_ledger": led[g]})
        rec["ledger_total"] = led_total
        rec.update({
            "finish": fin,
            "pump": fin2,
            "cpu": cpu,
            "groups": gstat,
            "witness_len": len(d.witness.events),
            "witness_head": " -> ".join(d.witness.events[:16]),
            "pending_counts": dict(d.sched._store_event_pending_counts),
            "has_state": bool(d.sched._reqs_to_store),
        })
    except Exception as exc:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rec["tb"] = traceback.format_exc()[-2000:]
    rec["status"] = "ok" if not rec.get("error") else "ERR"
    return rec, d


def summarize(rec):
    out = []
    for gs in rec.get("groups", []):
        out.append("p%d:q=%d gpu=%d hash=%d tok_full=%d st=%d"
                   % (gs["g"], gs["q"], gs["gpu_blocks"], gs["gpu_hashed"],
                      gs["token_full_pages"], gs.get("stored_ledger")))
    return " | ".join(out)


def main():
    mf = os.path.join(HERE, "stage3_mode.txt")
    if len(sys.argv) > 1:
        which = sys.argv[1]
    elif os.path.exists(mf):
        which = open(mf).read().strip()
    else:
        which = "trace"
    if which == "trace":
        log("== trace: P=300 total=420 dec=4 spec=3 ==")
        rec, d = run_case("trace", 300, 420, trace=True)
        log("status", rec["status"], rec.get("error", ""))
        log("summary", summarize(rec))
        if rec.get("error"):
            log("ERROR", rec["error"])
            log(rec["tb"])
        else:
            log("finish", json.dumps({k: rec["finish"][k] for k in
                                     ("delay_free", "pending_after_finish",
                                      "state_left")}, default=str))
            log("pump", rec["pump"])
            log("witness head:", rec.get("witness_head"))
            log(json.dumps(rec["groups"], indent=1))
    elif which == "diag":
        d = StoreDriver(num_gpu=1024, num_cpu=512)
        g = d.gpu
        log("gpu_mgr pool is sched pool:",
            g.block_pool is d.sched._gpu_block_pool)
        for i, m in enumerate(g.coordinator.single_type_managers):
            log(i, type(m).__name__, "block_size=", getattr(m, "block_size", "?"),
                "spec=", type(m.kv_cache_spec).__name__,
                "ratio=", getattr(m.kv_cache_spec, "compress_ratio", "n/a"),
                "window=", getattr(m.kv_cache_spec, "sliding_window", "n/a"),
                "sched_bs=", getattr(m, "scheduler_block_size", "?"))
        log("hash_block_size:", d.hash_bs, "pages:", d.pages)
        log("cpu groups:",
            [(type(x.kv_cache_spec).__name__, x.kv_cache_spec.block_size)
             for x in d.sched.cpu_kv_cache_config.kv_cache_groups])
        log("gpu groups:",
            [(type(x.kv_cache_spec).__name__, x.kv_cache_spec.block_size)
             for x in d.cfg.kv_cache_groups])
    elif which == "matrix":
        rows = []
        for gname, q in GROUPS:
            kmax = max(1, 8192 // q)
            for k in sorted({1, 2, 3, max(1, kmax - 1), kmax}):
                for T in (k * q - 1, k * q, k * q + 1):
                    if T < 1 or T > 8192:
                        continue
                    P = T
                    rec, _ = run_case("%s:k%d:T%d" % (gname, k, T), P, T,
                                      trace=False, num_gpu=max(256, 4096))
                    rows.append(rec)
                    log("%-16s %-6s %s" % (rec["name"], rec["status"],
                                           summarize(rec)))
        log("MATRIX_JSON " + json.dumps(rows))
    elif which == "sweep":
        rows = []
        for gname, q in GROUPS:
            kmax = max(1, 8192 // q)
            for k in sorted({1, 2, 3, max(1, kmax - 1), kmax}):
                T = k * q
                for fam in ("dec", "pre"):
                    if fam == "dec":
                        P = max(1, min(256, T - 4))
                        if T - P < 4:
                            continue
                    else:
                        P = T
                    for aware in (False, True):
                        rec, _ = run_case("%s_%s_k%d_%s" % (
                            fam, gname, k, "ctl" if aware else "stk"),
                            P, T, trace=False, ratio_aware=aware,
                            num_gpu=max(512, min(8192, 3 * T)))
                        rows.append(rec)
                        g = [x for x in rec.get("groups", []) if x["q"] == q]
                        gg = g[0] if g else {}
                        log("%-18s %-5s exp=%-4s hash=%-4s store=%-4s %s" % (
                            rec["name"], rec["status"],
                            gg.get("token_full_pages"), gg.get("gpu_hashed"),
                            gg.get("stored_ledger"), summarize(rec)))
        log("SWEEP_JSON " + json.dumps(rows))
    elif which == "decode":
        # decode-reachability sweep, stock vs control
        for aware in (False, True):
            for total in (512, 1024, 4096):
                rec, _ = run_case("dec%d_%s" % (total, "ctl" if aware else "stk"),
                                  256, total, trace=False,
                                  ratio_aware=aware, num_gpu=4096)
                log("%-12s ratio_aware=%-5s %-6s %s" %
                    (rec["name"], aware, rec["status"], summarize(rec)))
    elif which == "finish_v":
        VERT = {"G0": (31, 32, 33), "G1": (1, 2, 3),
                "G2": (127, 128, 129), "G3": (2047, 2048, 2049),
                "G4": (511, 512, 513)}
        for gname, q in GROUPS:
            for k in VERT[gname]:
                T = k * q
                P = T - 4
                for tag, aware, flush in (("stk", False, False),
                                          ("ctl", True, False),
                                          ("ctlF", True, True)):
                    name = "finv_%s_k%d_%s" % (gname, k, tag)
                    rec, _ = run_case(name, P, T, ratio_aware=aware,
                                      flush_before_finish=flush,
                                      num_gpu=max(512, min(8192, 2 * T)))
                    g = [x for x in rec.get("groups", []) if x["q"] == q]
                    gg = g[0] if g else {}
                    log("%-18s %-5s exp=%-5s hash=%-5s st=%-5s flush=%s"
                        % (name, rec["status"], gg.get("token_full_pages"),
                           gg.get("gpu_hashed"), gg.get("stored_ledger"),
                           rec.get("flush_scan_blocks")))
    elif which == "swa":
        for q in (32, 2, 8):
            for T, P in ((4096, 4092), (4100, 4092), (8192, 8188)):
                name = "swa_q%d_T%d" % (q, T)
                rec, _ = run_case(name, P, T, num_gpu=max(512, min(8192, 2 * T)))
                g = [x for x in rec.get("groups", []) if x["q"] == q]
                gg = g[0] if g else {}
                log("%-14s %-5s exp=%-4s hash=%-4s st=%-4s %s"
                    % (name, rec["status"], gg.get("token_full_pages"),
                       gg.get("gpu_hashed"), gg.get("stored_ledger"),
                       summarize(rec)))
    elif which == "finish2":
        for gname, q in GROUPS:
            for k in (1, 2, 3, 4):
                T = k * q
                if T < 8:
                    continue
                for fam, P in (("pre", T), ("dec", T - 4)):
                    if P < 1:
                        continue
                    for tag, aware, flush in (
                            ("stk", False, False), ("ctl", True, False),
                            ("ctlF", True, True)):
                        name = "fin2_%s_%s_k%d_%s" % (fam, gname, k, tag)
                        rec, _ = run_case(name, P, T, ratio_aware=aware,
                                          flush_before_finish=flush,
                                          num_gpu=max(512, min(8192, 3 * T)))
                        g = [x for x in rec.get("groups", []) if x["q"] == q]
                        gg = g[0] if g else {}
                        log("%-20s %-5s exp=%-4s hash=%-4s st=%-4s flush=%s %s"
                            % (name, rec["status"],
                               gg.get("token_full_pages"), gg.get("gpu_hashed"),
                               gg.get("stored_ledger"),
                               rec.get("flush_scan_blocks"), summarize(rec)))
    elif which == "preempt":
        d = StoreDriver(num_gpu=1024, num_cpu=512)
        req = d.new_request(320)
        r0 = d.step(req, 320)
        r1 = d.step(req, 4)
        log("step0 scan=%d pend=%d" % (r0["scan_store_blocks"],
                                       r0["pending_events"]))
        log("step1 scan=%d pend=%d" % (r1["scan_store_blocks"],
                                       r1["pending_events"]))
        pre = d.preempt_event(req)
        log("preempt_event:", json.dumps(pre, default=str))
        log("cpu after preempt:", json.dumps(d.cpu_stats(), default=str))
        log("ledger after preempt:", d.ledger_groups())
        # resume: real scheduler zeroes num_computed_tokens and re-prefills
        r2 = d.step(req, 324, resumed=True)
        log("resume step scan=%d pend=%d" % (r2["scan_store_blocks"],
                                             r2["pending_events"]))
        gpu_ids = d._ids(req.request_id)
        d.finish(req)
        loops = d.pump(timeout=10.0)
        log("after finish pump loops=%d pending_mgr=%d pending_counts=%s"
            % (loops, len(d.sched._store_event_to_blocks),
               dict(d.sched._store_event_pending_counts)))
        log("cpu final:", json.dumps(d.cpu_stats(), default=str))
        log("ledger final:", d.ledger_groups())
    elif which == "finish":
        # exact-block-end finish, stock vs control(flush before finish)
        for gname, q in GROUPS:
            for k in (1, 2, 3):
                T = k * q
                if T > 8192:
                    continue
                rec, _ = run_case("fin_%s_k%d" % (gname, k), T, T, trace=False,
                                  num_gpu=4096)
                log("%-14s %-6s %s  last_state=%s" % (
                    rec["name"], rec["status"], summarize(rec),
                    rec["has_state"]))
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    main()
