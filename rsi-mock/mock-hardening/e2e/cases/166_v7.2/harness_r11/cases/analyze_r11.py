#!/usr/bin/env python3
"""Summarize one R11 run: probe jsonl + driver jsonl + serve log -> evidence.

Usage:
  python3 analyze_r11.py <tag> <probe.jsonl> <driver.jsonl> <serve.log> <mode>

mode: stock | marked | flip   (flip = sensitivity control, corruption injected
                                at the DMA leaf *after* the copy)

Writes <work>/logs/<tag>.evidence.txt and <tag>.evidence.json next to the
inputs' directory, and prints the same text.
"""
from __future__ import annotations

import json
import os
import re
import sys


def load_jsonl(path):
    rows = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
    except FileNotFoundError:
        pass
    return rows


def kind(rows, k, dir_=None):
    out = [r for r in rows if r.get("kind") == k]
    if dir_ is not None:
        out = [r for r in out if r.get("dir") == dir_]
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    probe_path = sys.argv[2] if len(sys.argv) > 2 else "/work/logs/r11.jsonl"
    driver_path = sys.argv[3] if len(sys.argv) > 3 else "/work/logs/driver.jsonl"
    serve_path = sys.argv[4] if len(sys.argv) > 4 else f"/work/logs/{tag}.log"
    mode = sys.argv[5] if len(sys.argv) > 5 else "stock"

    P = load_jsonl(probe_path)
    D = load_jsonl(driver_path)
    serve = ""
    try:
        with open(serve_path, "r", encoding="utf-8", errors="replace") as fh:
            serve = fh.read()
    except FileNotFoundError:
        pass

    lines = []
    ev = {"tag": tag, "mode": mode}

    def p(s=""):
        lines.append(s)

    # ---------------- engine-side facts ----------------
    ready = kind(P, "probe_ready")
    wrapped = ready[-1].get("wrapped") if ready else None
    winit = kind(P, "worker_init")
    w0 = winit[-1] if winit else {}
    bind = kind(P, "bind_meta")
    b0 = bind[-1] if bind else {}
    ev["probe_wrapped"] = wrapped
    ev["worker_init"] = w0
    ev["bind_meta"] = b0

    m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", serve)
    gpu_kv_tokens = int(m.group(1).replace(",", "")) if m else None
    m = re.search(r"allocating (\d+) CPU blocks", serve)
    cpu_blocks = int(m.group(1)) if m else None
    m = re.search(r"(\d+) unique GPU KV tensors", serve)
    n_tensors = int(m.group(1)) if m else None
    ev["serve"] = {
        "gpu_kv_tokens": gpu_kv_tokens,
        "cpu_blocks": cpu_blocks,
        "unique_gpu_kv_tensors": n_tensors,
        "init_failed": "Engine core initialization failed" in serve,
        "tracebacks": serve.count("Traceback (most recent call last)"),
        "r11_probe_install_fail": "r11 probe install failed" in serve,
    }

    loads = kind(P, "copy_done", "load")
    stores = kind(P, "copy_done", "store")
    launches = kind(P, "launch_copy")
    n_launch_store = len([x for x in launches if x.get("dir") == "store"])
    n_launch_load = len([x for x in launches if x.get("dir") == "load"])
    pm = kind(P, "prefix_match")
    metas = kind(P, "build_meta")
    n_meta_load = sum(1 for x in metas if (x.get("n_load") or 0) > 0)
    wbind = kind(P, "worker_bind_meta")
    n_wbind_load = sum(1 for x in wbind if (x.get("n_load_gpu") or 0) > 0)

    ev["counts"] = {
        "launch_store": n_launch_store,
        "launch_load": n_launch_load,
        "copy_done_store": len(stores),
        "copy_done_load": len(loads),
        "prefix_match": len(pm),
        "build_meta_with_load": n_meta_load,
        "worker_bind_with_load": n_wbind_load,
        "max_store_gpu_per_step": max((x.get("n_store_gpu") or 0) for x in wbind) if wbind else 0,
        "worker_bind_rows": len(wbind),
        "worker_inits": len(winit),
        "probe_process_pids": sorted({r.get("pid") for r in P if r.get("pid")}),
    }

    p("=" * 78)
    p(f"R11 EVIDENCE  tag={tag}  mode={mode}")
    p("=" * 78)
    p(f"probe wrapped   : {wrapped}")
    p(f"worker          : {w0}")
    p(f"bind_meta       : {b0}")
    p(f"serve           : {ev['serve']}")
    p(f"counts          : {ev['counts']}")
    p("")

    # ---------------- prefix_match (can a load happen at all?) ----------------
    p("-- prefix_match / CPU offload decision (scheduler side) --")
    p(f"{'req':<28} {'ntok':>5} {'gpu_computed':>12} {'cpu_hit':>8} {'max_hit':>8}")
    for r in pm:
        p(f"{str(r.get('req'))[:28]:<28} {str(r.get('num_tokens')):>5} "
          f"{str(r.get('computed')):>12} {str(r.get('cpu_hit')):>8} "
          f"{str(r.get('max_hit_len')):>8}")
    cpu_hits = [r for r in pm if isinstance(r.get("cpu_hit"), int) and r["cpu_hit"] > 0]
    ev["prefix_cpu_hit_rows"] = cpu_hits
    ev["prefix_max_cpu_hit"] = max((r.get("cpu_hit") or 0) for r in pm) if pm else None
    ev["prefix_min_computed"] = min((r.get("computed") or 0) for r in pm) if pm else None
    p("")

    # ---------------- geometry + prefix-cache lookups ----------------
    mgi = kind(P, "mgr_init")
    ev["mgr_init"] = mgi[-1] if mgi else {}
    p(f"-- scheduler geometry: {ev['mgr_init']}")
    hits = kind(P, "hit")
    if hits:
        p(f"-- find_longest_cache_hit lookups: {len(hits)} "
          f"(pool_blocks -> (n_hashes,max_hit,hit_len))")
        seen = {}
        for r in hits:
            seen.setdefault((r.get("cls"), r.get("pool_blocks")), []).append(r)
        for key, rs in seen.items():
            nz = [r for r in rs if (r.get("hit_len") or 0) > 0]
            p(f"   {key}: {len(rs)} lookups, {len(nz)} with hit_len>0"
              f"  last={ {k: rs[-1].get(k) for k in ('n_hashes','max_hit_len','hit_len','per_group_blocks','hash_map_size','lookup_ids','stored_hash_count','key_matches','raw_matches')} }")
            for r in nz[-4:]:
                p(f"      HIT {r.get('hit_len')} of {r.get('max_hit_len')}"
                  f" per_group={r.get('per_group_blocks')} pool={r.get('pool_blocks')}")
        km = [r for r in hits if r.get("key_matches")]
        p(f"   lookups where the registered CPU key WAS found: {len(km)}"
          f" (key = lookup hash idx, group id)")
        for r in km[:8]:
            p(f"      key_matches={r.get('key_matches')} raw_matches={r.get('raw_matches')}"
              f" -> hit_len={r.get('hit_len')} per_group={r.get('per_group_blocks')}"
              f" map={r.get('hash_map_size')}")
    sc = kind(P, "store_complete")
    ev["store_complete"] = sc[-1] if sc else {}
    if sc:
        p(f"-- store completions (CPU hash registration): {len(sc)}")
        for r in sc[-6:]:
            p(f"   n_cpu={r.get('n_cpu')} cpu_ids={r.get('cpu_block_ids')} "
              f"hash_ids={r.get('hash_ids')} map_before={r.get('cpu_hash_map_before')}")
        done = kind(P, "store_complete_done")
        if done:
            p(f"   last cpu_hash_map_after={done[-1].get('cpu_hash_map_after')}")
    scans = kind(P, "store_scan")
    ev["store_scan_last"] = scans[-1] if scans else {}
    if scans:
        p(f"-- last store_scan: {json.dumps(scans[-1].get('reqs'))[:600]}")
        p(f"   gsz={scans[-1].get('gsz')} num_groups={scans[-1].get('num_groups')}")
    p("")

    # ---------------- load copy events (the content evidence) ----------------
    p("-- LOAD (H2D) copy events: content consistency --")
    if not loads:
        p("  (none)")
    for r in loads:
        p(f"  idx={r.get('idx')} n_src={r.get('n_src')} n_dst={r.get('n_dst')} "
          f"src_head={r.get('src_head')} dst_head={r.get('dst_head')}")
        p(f"    sha_src_pre   = {r.get('sha_src_pre')}")
        p(f"    sha_src_marked= {r.get('sha_src_marked')}")
        p(f"    sha_src_post  = {r.get('sha_src_post')}")
        p(f"    sha_dst_pre   = {r.get('sha_dst_pre')}")
        p(f"    sha_dst_post  = {r.get('sha_dst_post')}")
        p(f"    content_match = {r.get('content_match')}  dst_changed={r.get('dst_changed')}"
          f"  src_changed={r.get('sha_src_changed')}")
        src_start = r.get("sha_src_marked") or r.get("sha_src_pre")
        csc = r.get("cpu_src_changed_during_copy")
        if csc is None:
            csc = (src_start != r.get("sha_src_post"))
        gmp = r.get("gpu_matches_pristine")
        if gmp is None:
            gmp = (r.get("sha_dst_pre") is not None
                   and r.get("sha_dst_pre") == r.get("sha_dst_post"))
        p(f"    cpu_src_changed_during_copy={csc}  gpu_matches_pristine={gmp}"
          f"  src_changed_during_dma={r.get('src_changed_during_dma')}")
        p(f"    bytes: src={r.get('src_nbytes')} dst={r.get('dst_nbytes')}"
          f"  (mark_on={r.get('mark_on')} byte=0x{(r.get('mark_byte') or 0):02X})")
        p(f"    marker_frac_dst={r.get('marker_frac_dst')}"
          f"  per_block_min={r.get('marker_per_block_min')}"
          f"  marker_frac_src={r.get('marker_frac_src')}")
        if r.get("content_match") is False:
            p(f"    first_diff: block_idx={r.get('first_diff_block_idx')}"
              f" offset={r.get('first_diff_offset')}"
              f" ref_len={r.get('first_diff_ref_len')}"
              f" got_len={r.get('first_diff_got_len')}")
        if r.get("flipped"):
            p(f"    flipped={r.get('flipped')} at offset {r.get('flip_at')}")
        p(f"    dur_s={r.get('dur_s')}")
    p("")

    p("-- STORE (D2H) copy events (corroboration; full analysis is W2/R5) --")
    for r in stores[:6]:
        p(f"  idx={r.get('idx')} n_src={r.get('n_src')} n_dst={r.get('n_dst')}"
          f" sha_src_pre={r.get('sha_src_pre')} sha_dst_post={r.get('sha_dst_post')}"
          f" content_match={r.get('content_match')} dst_changed={r.get('dst_changed')}")
    if len(stores) > 6:
        p(f"  ... {len(stores) - 6} more store copy_done")
    p("")

    # ---------------- driver ----------------
    reqs = [d for d in D if d.get("kind") == "req_done"]
    done = [d for d in D if d.get("kind") == "driver_done"]
    d0 = done[-1] if done else {}
    p("-- driver requests --")
    for r in reqs:
        p(f"  {str(r.get('label')):<14} idx={r.get('idx'):<5} len={r.get('prompt_len')}"
          f" mt={r.get('max_tokens')} code={r.get('code')} "
          f"elapsed={r.get('elapsed_s')}s finish={r.get('finish')}"
          f" usage={r.get('usage')}")
    p(f"driver_done: triggered={d0.get('triggered')} attempts={d0.get('attempts')} "
      f"loads={d0.get('loads')}")
    ev["driver"] = {"triggered": d0.get("triggered"), "attempts": d0.get("attempts"),
                    "loads": d0.get("loads"),
                    "codes": [(r.get("label"), r.get("code")) for r in reqs]}
    p("")

    # ---------------- verdict ----------------
    all_match = bool(loads) and all(r.get("content_match") is True for r in loads)
    marked = bool(loads) and all(r.get("mark_on") for r in loads)
    fracs = [r.get("marker_frac_dst") for r in loads if r.get("marker_frac_dst") is not None]
    min_frac = min(fracs) if fracs else None
    bad = [r for r in loads if r.get("content_match") is False]
    if not loads:
        verdict = "UNREACHABLE"
        cpu_max = max((r.get("cpu_hit") or 0 for r in pm), default=None) if pm else None
        cp_min = min((r.get("computed") or 0 for r in pm), default=None) if pm else None
        done_rows = kind(P, "store_complete_done")
        why = (f"no H2D copy_done (load) event was issued; prefix_match rows={len(pm)} "
               f"(max cpu_hit={cpu_max}, min computed={cp_min}), store copy_done="
               f"{len(stores)}, max CPU hash map="
               f"{done_rows[-1].get('cpu_hash_map_after') if done_rows else None}")
    elif mode == "flip":
        ok = bool(bad) and all(
            b.get("flipped") and b.get("first_diff_offset") == b.get("flip_at")
            for b in bad
        )
        verdict = "SENSITIVITY_OK" if ok else "SENSITIVITY_WEAK"
        why = ("injected 1-byte corruption after the copy was detected by the digest "
               "checker at exactly the injected offset "
               f"({[b.get('first_diff_offset') for b in bad]})") if ok else \
              ("corruption was injected but the checker did not localize it to the "
               f"injected offset (bad_rows={len(bad)})")
    elif bad:
        verdict = "MISMATCH_DETECTED"
        why = f"{len(bad)} of {len(loads)} load copies failed the sha1 byte comparison"
    elif all_match:
        verdict = "NO_MISMATCH_OBSERVED"
        why = (f"{len(loads)} load copies; sha1(src_post)==sha1(dst_post) over all "
               f"tensors of every transferred block"
               + (f"; marker fraction on GPU dst min={min_frac}" if min_frac is not None else ""))
    else:
        verdict = "INCONCLUSIVE"
        why = "load events present but digest fields missing"
    ev["verdict"] = verdict
    ev["verdict_why"] = why
    ev["load_rows"] = loads
    ev["store_rows_sample"] = stores[:6]

    p("-" * 78)
    p(f"VERDICT: {verdict}")
    p(f"WHY    : {why}")
    p("-" * 78)

    text = "\n".join(lines) + "\n"
    outdir = os.path.dirname(probe_path) or "."
    try:
        with open(os.path.join(outdir, f"{tag}.evidence.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        with open(os.path.join(outdir, f"{tag}.evidence.json"), "w", encoding="utf-8") as fh:
            json.dump(ev, fh, indent=1, default=str)
    except Exception as exc:  # noqa: BLE001
        print(f"[analyze] write failed: {exc}")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
