#!/usr/bin/env python3
# 场景编排统一调度器（50-69，#548）—— 单打 / 混合 / 比例可调 / duration 门 / 崩溃如实暴露。
#
# 设计（对齐 50-69 §2）：
#   · 读 scene_profiles.tsv 场景定义；--scenes a,b,c 指定，--weight w1,w2,w3 指定比例
#     （缺省读 tsv 的 weight 列）；单场景 = weight 显式 1.0 或只给一个 scene。
#   · 每个 scene 构造「样本池」：
#     - builder 1/2/4/5 → 读 mini.jsonl（builder2 用 meta.dialogue；builder4 流式；
#       builder5 前缀复用 = 固定 16K 前缀 + 变化后缀）；
#     - builder 3 → 官方档 LOAD=official,SPLIT=<档> 取样本，或载荷等价 LOAD=equiv,TARGET_TOKENS=N
#       （复用 longcode_client 的 build_prompts 语义，本文件内置于最小实现）。
#   · 权重归一化 → 每场景期望请求数 = round(total × P_i)（total 由 --requests 或 duration×QPS 推）。
#     放回抽样（seed 固定）→ 合并 shuffle → 单 ThreadPoolExecutor(concurrency) 并发发。
#   · duration 门：默认按 --requests 总数一轮打尽；--duration 秒时按时间续抽直到到点。
#   · 崩溃探活（路线 B）：每批前探 SMG /health + P/D /v1/models 三通；不通 → 停止 + crash=1 如实 FAIL。
#   · 判据：复用 bench_client._post / criteria_ok（per-scene 判据 ok/long/chat/stream/prefix）。
#
# 用法（容器内；干净解释器）：
#   python3 scene_mixer.py --base-url http://127.0.0.1:18000 --model glm-5 \
#     --scenes gsm8k,mt_bench,longcode_equiv --weight 0.3,0.5,0.2 \
#     --requests 300 --concurrency 32 --out .../mixed.json
#   python3 scene_mixer.py --base-url ... --scenes mt_bench --requests 40 ...   # 单场景
# 输出 mixed.json：{scenes:[...], per_scene:{scene:{ok,total,failed,...}}, summary, crash}
import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import sys
import time
import urllib.request as ur
import urllib.error

# 让 import 找到同目录 bench_client
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_client import _post, criteria_ok  # noqa: E402


def _load_profiles(tsv):
    scenes = {}
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("scene\t"):
                continue
            c = line.split("\t")
            if len(c) < 10:
                continue
            scenes[c[0]] = {
                "category": c[1], "endpoint": c[2], "builder": int(c[3]),
                "data_src": c[4], "payload_cfg": c[5], "criteria": c[6],
                "risk_targets": c[7], "weight": float(c[8]), "enabled": c[9] == "1",
            }
    return scenes


def _parse_cfg(cfg):
    out = {}
    for tok in (cfg or "").split(","):
        tok = tok.strip()
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def _load_mini(path):
    samples = []
    base = "/mock_910b"
    full = path if path.startswith("/") else os.path.join(base, path)
    if not os.path.exists(full):
        return []  # 数据未拉 → 空池 → main 报「样本池为空」MAIL 诚实 FAIL，不糊弄
    for line in open(full, encoding="utf-8"):
        line = line.strip()
        if line:
            samples.append(json.loads(line))
    return samples


def _load_official_split(split, base="/mock_910b/tb/golden/longcodebench_data/LQA"):
    path = os.path.join(base, f"{split}.json")
    samples = []
    for rec in json.load(open(path, encoding="utf-8")):
        p = rec.get("prompt", "")
        if p:
            samples.append({"input": p, "golden": "", "meta": {"target_tokens": len(p) // 4}})
    return samples


def _load_equiv(target_tokens, corpus, num, rng):
    """载荷等价：从仓内真实 .py 文件抽段落拼到近似 target 长度（语义对齐 longcode_client）。"""
    files = []
    for root, _dirs, fs in os.walk(corpus):
        for fn in fs:
            if fn.endswith(".py"):
                files.append(os.path.join(root, fn))
    if not files:
        return []
    rng.shuffle(files)
    samples = []
    for k in range(num):
        f = files[k % len(files)]
        try:
            text = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            text = ""
        if not text:
            text = "def f(x): return x\n" * 50
        # 近似 token：4 字符 ≈ 1 token 是乐观估计——仓内 .py 实测最稀疏 ~5.12 字符/token
        #（2800 字符只出 547~591 token）⟹ target×4 会擦 0.85×target 门槛（595）失败；
        # 用 ×5 保底（3500 字符 → 最稀疏也 ~680 token），上界安全（真实引擎实测 pt≥4180 仍 200）。
        need = max(1, int(target_tokens * 5))
        if len(text) < need:
            text = text * (need // max(len(text), 1) + 1)
        text = text[:need]
        samples.append({"input": text, "golden": "", "meta": {"target_tokens": target_tokens}})
    return samples


def _prefix_samples(pool, prefix_chars, rng, suffix_suffix="_任务：请解释该代码。\n"):
    """前缀复用：把池内每个样本变成 固定前缀 + 各自后缀（多请求同前缀 → prefix-cache 命中）。"""
    prefix = "".join(rng.choices("abcdef0123456789 \n", k=prefix_chars))
    out = []
    for s in pool:
        out.append({"input": prefix + "\n" + (s.get("input", "")[:1200] or "x=\n") + suffix_suffix,
                    "golden": s.get("golden", ""), "meta": s.get("meta", {})})
    return out


def _builder_of(prof):
    return prof["builder"]


def _build_pool(prof):
    b = _builder_of(prof)
    cfg = _parse_cfg(prof["payload_cfg"])
    rng = random.Random(7)
    # data_src="载荷等价（仓内 .py）" 是伪数据源标记 → 走仓内 .py 载荷等价池（stream_long/prefix_share 亦复用）
    if prof["data_src"].startswith("载荷等价"):
        pool = _load_equiv(int(cfg.get("TARGET_TOKENS", "700")), "/mock_910b", 64, rng)
    elif b in (1, 2, 4, 5):
        pool = _load_mini(prof["data_src"])
    else:  # 3 长上下文
        load = cfg.get("LOAD", "official")
        if load == "official":
            pool = _load_official_split(cfg.get("SPLIT", "36K"))
        else:
            pool = _load_equiv(int(cfg.get("TARGET_TOKENS", "700")), "/mock_910b", 64, rng)
    if b == 5:
        pool = _prefix_samples(pool, int(cfg.get("PREFIX_CHARS", "16000")), rng)
    return pool


def _pick_samples(pool, want, rng):
    """放回抽样 want 个；pool 空则返回空。"""
    if not pool:
        return []
    return [rng.choice(pool) for _ in range(want)]


def _collect_body(prof, sample, model, max_tokens, builder):
    """构造 payload：builder2 → chat messages；4 → stream；1/3/5 → completions。"""
    meta = sample.get("meta", {})
    dialogue = meta.get("dialogue")
    if builder == 2 and dialogue:
        messages = [{"role": t.get("role", "user"), "content": t.get("content", "")} for t in dialogue]
        endpoint = "/v1/chat/completions"
        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": 0.0, "stream": False}
        return endpoint, body
    if builder == 4:
        messages = ([{"role": "user", "content": sample.get("input", "")}]
                    if not dialogue else
                    [{"role": t.get("role", "user"), "content": t.get("content", "")} for t in dialogue])
        endpoint = "/v1/chat/completions"
        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": 0.0, "stream": True}
        return endpoint, body
    endpoint = "/v1/completions"
    body = {"model": model, "prompt": sample.get("input", ""),
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    return endpoint, body


class FakeArgs:
    """判据需要 args.builder；这里 per-scene 给。"""
    def __init__(self, builder):
        self.builder = builder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenes", required=True, help="逗号 scene 名（须在 scene_profiles.tsv）")
    ap.add_argument("--weight", default=None, help="逗号权重（与 --scenes 对齐；缺省读 tsv weight）")
    ap.add_argument("--profile-tsv", default="/mock_910b/_c48smg_artifacts/risk/scene_profiles.tsv")
    ap.add_argument("--requests", type=int, default=120, help="混合请求总数（默认按请求轮打尽）")
    ap.add_argument("--duration", type=int, default=0, help=">0 时按秒数续抽直到到点（覆盖 --requests）")
    ap.add_argument("--output-len", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="mixed")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smg-port", type=int, default=18000)
    ap.add_argument("--p-port", type=int, default=19200)
    ap.add_argument("--d-port", type=int, default=19201)
    ap.add_argument("--no-probe", action="store_true",
                    help="跳过批次前置三端口探活（单点 proxy 直连压测用；故障由请求级 5xx 如实暴露）")
    args = ap.parse_args()

    profs = _load_profiles(args.profile_tsv)
    names = [s.strip() for s in args.scenes.split(",") if s.strip()]
    weights = None
    if args.weight:
        weights = [float(x) for x in args.weight.split(",") if x.strip()]
    if weights is None:
        weights = [profs[n]["weight"] for n in names]
    if len(names) != len(weights):
        print(f"[scene_mixer] FAIL：scenes({names}) 与 weight({weights}) 长度不一致")
        return 1
    for n in names:
        if n not in profs:
            print(f"[scene_mixer] FAIL：未知 scene {n}")
            return 1
        if not profs[n]["enabled"]:
            print(f"[scene_mixer] WARN：scene {n} enabled=0（数据未拉/未排期），按 0 请求")
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    rng = random.Random(args.seed)
    # 各场景样本池
    pools = {n: _build_pool(profs[n]) for n in names}
    empty = [n for n in names if not pools[n]]
    if empty:
        print(f"[scene_mixer] FAIL：scenes {empty} 样本池为空（mini.jsonl 缺失或官方档不存在）")
        return 1

    # 目标请求数分配（--requests 按比例切；--duration 时用 QPS 估算 → 一轮是一批）
    if args.duration > 0:
        # QPS 目标取 1 批 = --requests 规模，按 duration 折算批数
        batches = max(1, int(args.duration / max(1, int(args.requests / max(1, args.concurrency)) * 2)))
        want_total = args.requests * batches
    else:
        want_total = args.requests
    want = {n: max(1, round(want_total * probs[i])) for i, n in enumerate(names)}

    # 采样拼混合队列 + shuffle
    queue = []
    for i, n in enumerate(names):
        picked = _pick_samples(pools[n], want[n], rng)
        for s in picked:
            queue.append((n, s))
    rng.shuffle(queue)

    print(f"[scene_mixer] {args.name}: scenes={names} 权重={[round(p,3) for p in probs]} "
          f"请求分配={want} 混合队列={len(queue)} segd seed={args.seed} conc={args.concurrency}")

    def alive():
        for port, path in ((args.p_port, "v1/models"), (args.d_port, "v1/models"), (args.smg_port, "health")):
            try:
                with ur.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=5) as r:
                    if r.status != 200:
                        return False
            except Exception:  # noqa: BLE001
                return False
        return True

    def run_one(item):
        n, s = item
        b = _builder_of(profs[n])
        endpoint, body = _collect_body(profs[n], s, args.model, args.output_len, b)
        status, usage, finish, lat_ms, err, chunks, delta, done = _post(
            args.base_url, endpoint, body, args.timeout, stream=(b == 4))
        stream_meta = {"chunks": chunks, "delta": delta, "done": done}
        fargs = FakeArgs(b)
        ok, detail = criteria_ok(fargs, status, usage, finish, stream_meta,
                                 s.get("meta", {}).get("target_tokens", 0), s.get("meta", {}), lat_ms, err)
        return {"scene": n, "builder": b, "ok": ok, "status": status,
                "pt": usage.get("prompt_tokens", 0), "ct": usage.get("completion_tokens", 0),
                "finish": finish, "target": s.get("meta", {}).get("target_tokens", 0),
                "latency_ms": round(lat_ms, 1) if lat_ms else None,
                "chunks": detail["chunks"], "delta_chars": detail["delta"], "done": detail["done"],
                "error": err}

    results = []
    crash = 0
    crash_reason = ""
    T0 = time.time()
    T_END = (T0 + args.duration) if args.duration > 0 else None
    batched = 0
    while batched < len(queue) or (T_END and time.time() < T_END):
        if not args.no_probe and not alive():
            crash = 1
            crash_reason = (f"round 探活失败（SMG:{args.smg_port} 或 P:{args.p_port} 或 D:{args.d_port} 不可达）"
                            f"—— 已打 {batched}/{len(queue)}")
            break
        batch = queue[batched:batched + args.concurrency]
        if not batch:
            if not T_END:
                break
            # duration 模式队列耗尽 → 按权重续抽
            for i, n in enumerate(names):
                queue.extend((n, s) for s in _pick_samples(pools[n], max(1, round(args.requests * probs[i])), rng))
            rng.shuffle(queue)
            continue
        with cf.ThreadPoolExecutor(max_workers=min(args.concurrency, len(batch))) as ex:
            results.extend(list(ex.map(run_one, batch)))
        batched += len(batch)
        if T_END:
            print(f"[scene_mixer] 已打 {batched} 条（剩余 {int(T_END - time.time())}s）...")
    T1 = time.time()

    # per-scene 汇总
    per_scene = {}
    for r in results:
        ps = per_scene.setdefault(r["scene"], {"ok": 0, "total": 0, "failed": 0,
                                               "server_errors": 0, "p50_lat": []})
        ps["total"] += 1
        if not r["ok"]:
            ps["failed"] += 1
            if r["status"] != 200 or r["error"]:
                ps["server_errors"] += 1
        else:
            ps["ok"] += 1
        if r.get("latency_ms"):
            ps["p50_lat"].append(r["latency_ms"])
    for ps in per_scene.values():
        ps["p50_ms"] = round(sorted(ps["p50_lat"])[len(ps["p50_lat"]) // 2], 1) if ps["p50_lat"] else None
        ps.pop("p50_lat", None)

    failed_total = sum(1 for r in results if not r["ok"])
    summary = {"name": args.name, "requests": len(results), "failed": failed_total,
               "server_errors": sum(1 for r in results if r["status"] != 200 or r["error"]),
               "crash": crash, "crash_reason": crash_reason,
               "wallclock_s": round(T1 - T0, 1), "batch_size": args.concurrency}
    payload = {"scenes": [{"name": n, "builder": profs[n]["builder"], "criteria": profs[n]["criteria"],
                           "risk_targets": profs[n]["risk_targets"]} for n in names],
               "per_scene": per_scene, "per_request": results, "summary": summary}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    verdict = "PASS" if (failed_total == 0 and crash == 0) else "FAIL"
    print(f"[scene_mixer] {verdict} {args.name}: total={len(results)} failed={failed_total} "
          f"crash={crash} wall={summary['wallclock_s']}s")
    for n in names:
        ps = per_scene.get(n, {})
        print(f"   {n}: {ps.get('ok',0)}/{ps.get('total',0)} failed={ps.get('failed',0)} "
              f"p50={ps.get('p50_ms')}ms")
    for r in results[:10]:
        if not r["ok"]:
            print(f"   [fail] scene={r['scene']} status={r['status']} ct={r['ct']} "
                  f"chunks={r['chunks']}/{r['delta_chars']}/{r['done']} err={r['error'] or '-'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
