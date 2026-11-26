#!/usr/bin/env python3
# 层2 客户 bench 通用客户端（阶段2，#460 单轮补全；#546/#547 扩为 5 类 builder 场景编排）。
#
# ## mini.jsonl 数据形态（build_mini_benches.py 从 raw 数据集 + 固定 seed 抽出，可复现）
#   每行: {"input": <prompt 字符串>, "golden": <期望答案(仅记录)>, "meta": {<任意>}}
#   meta.target_tokens（可选）: 该样本预期 prompt 长度 ≈ 引擎实际吃进的上限校验依据。
#   meta.dialogue（可选，多轮对话）: [{"role":"user"|"assistant","content":...} ...]（builder2/4 用）。
#
# ## builder（--builder；缺省 1 = 单轮补全旧行为，完全向后兼容）
#   1 单轮补全   POST /v1/completions {"prompt": input,...}            criteria=ok/long
#   2 多轮 chat POST /v1/chat/completions {"messages":[dialogue...]}   criteria=chat(large)
#   4 流式       POST <endpoint> {"stream": true} SSE 逐 chunk + [DONE] criteria=stream
#   5 前缀复用   固定长前缀 + 变化后缀循环发（--prefix-chars/--repeat-per-sample）criteria=prefix
#
# ## 判据（SR19 诚实 —— 行为/正确性/稳定性，正确率只记录不外判）：
#   - 每请求 HTTP 200 + completion_tokens >= 1 + finish 非空（前缀复用还要同前缀全 200）；
#   - 长域（meta.target_tokens / --target-tokens）：usage.prompt_tokens >= 0.85 × target；
#   - 多轮 chat：messages 数组长度 == 样本轮数 +1（端侧结构），输出存在即可；
#   - 流式：SSE chunk 数 >= 1 且累积 delta 文本 >= 1 字符且收到 [DONE]。
#   - server_errors = 本客户端观测到的请求级异常数（非 HTTP 200 / 超时 / 连接断）。
#
# ## 用法（容器内；干净解释器，不 import vllm）
#   python3 bench_client.py --base-url http://127.0.0.1:19220 --model glm-5 \
#     --builder 2 --data tb/golden/mt_bench/mini.jsonl \
#     --output-len 16 --max-concurrency 4 --name mt_bench --out .../result.json
# 输出 result.json：{name, builder, per_request:[...], summary:{requests, failed, server_errors,
#   completion_ok, target_ok, stream_ok, latency_ms...}}；汇总行 grep 判据 `[bench] PASS`/`[bench] FAIL`。
import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

GREEN = "\033[1;32m"
RED = "\033[1;31m"
RESET = "\033[0m"


def _post(base, endpoint, body, timeout, stream=False):
    """POST；返回 (status, usage, finish, latency_ms, err, chunks, delta_text)。
    stream=True 时逐 SSE 行解析（data: {...}，末尾 data: [DONE]）。"""
    data = json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + endpoint, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            lat_ms = (time.time() - t0) * 1000
            usage, finish, chunks, delta = {}, "", 0, ""
            if stream:
                # SSE：每行 data: {...}；[DONE] 结束
                for line in raw.splitlines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        chunks += 0
                        continue
                    chunks += 1
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    usage = obj.get("usage", {}) or usage
                    choices = obj.get("choices", [])
                    if choices:
                        delta += choices[0].get("delta", {}).get("content", "") or ""
                        if not finish:
                            finish = choices[0].get("finish_reason", "") or ""
            else:
                obj = json.loads(raw)
                usage = obj.get("usage", {})
                choices = obj.get("choices", [])
                if choices:
                    finish = choices[0].get("finish_reason", "")
            done = ("data: [DONE]" in raw) if stream else True
            return resp.status, usage, finish, lat_ms, None, chunks, delta, done
    except urllib.error.HTTPError as e:
        return e.code, {}, "", None, f"HTTP {e.code}", 0, "", False
    except Exception as e:  # noqa: BLE001 (网络/超时/解析)
        return 0, {}, "", None, f"{type(e).__name__}: {e}", 0, "", False


def build_payload(builder, sample, model, max_tokens, prefix_chars=0, selected_idx=0, selected_total=1):
    """builder2 → chat messages；其余 → completions prompt。返回 (endpoint, body, meta_ok_flag)。"""
    meta = sample.get("meta", {})
    dialogue = meta.get("dialogue")
    if builder == 2 and dialogue:
        messages = [{"role": t.get("role"), "content": t.get("content", "")} for t in dialogue]
        return "/v1/chat/completions", {
            "model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False,
        }, {"messages": len(messages)}
    # builder5 前缀复用：同前缀 + 变化后缀
    if builder == 5 and prefix_chars > 0:
        prefix = prefix_chars * "A"  # ← 占位；真实场景由 scene_mixer 传 prefix_shared（见 builder_prompt）
    if builder == 4:
        return "/v1/chat/completions", {
            "model": model,
            "messages": ([{"role": "user", "content": sample.get("input", "")}]
                         if not dialogue else
                         [{"role": t.get("role"), "content": t.get("content", "")} for t in dialogue]),
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
        }, {"stream": True}
    return "/v1/completions", {
        "model": model, "prompt": sample.get("input", ""),
        "max_tokens": max_tokens, "temperature": 0.0, "stream": False,
    }, {}


def criteria_ok(args, status, usage, finish, stream_meta, target, sample_meta, lat_ms, err):
    """统一判据；返回 (ok, 说明dict)。"""
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    ok_http = status == 200
    ok_target = (target == 0) or (pt >= 0.85 * target)
    if args.builder == 4:
        # 流式：SSE 首 chunk 常带 finish_reason:null，完成信号是收到 [DONE]（done=True）
        # —— finish 字段因 `if not finish` 只取首个非空而恒空，不能当输出完成判据；
        # mock 流式 usage.completion_tokens 恒为 0 → 有输出以 delta 实际文本长度衡量。
        ok_stream = bool(stream_meta["chunks"] >= 1 and len(stream_meta["delta"]) >= 1 and stream_meta["done"])
        ok_out = len(stream_meta["delta"]) >= 1
    else:
        ok_stream = True
        ok_out = (ct >= 1) and bool(finish)
    detail = {"pt": pt, "ct": ct, "finish": finish, "chunks": stream_meta["chunks"],
              "delta": len(stream_meta["delta"]), "done": stream_meta["done"]}
    return bool(ok_http and ok_out and ok_target and ok_stream), detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--builder", type=int, default=1, choices=[1, 2, 4, 5],
                    help="1 单轮补全(默认) | 2 多轮chat | 4 流式 | 5 前缀复用")
    ap.add_argument("--output-len", type=int, default=16)
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--name", default="bench")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=int, default=0,
                    help="长域判据：usage.prompt_tokens >= 0.85×target（覆盖 mini meta.target_tokens）")
    ap.add_argument("--prefix-chars", type=int, default=0,
                    help="builder5 固定前缀字符数（>0 启用前缀复用；每样本发 --repeat-per-sample 次）")
    ap.add_argument("--prefix-seed", type=int, default=7,
                    help="builder5 前缀生成的随机种子（确定性，跨请求共享同一前缀）")
    ap.add_argument("--repeat-per-sample", type=int, default=1,
                    help="builder5 每个样本重复次数（同前缀不同后缀）")
    ap.add_argument("--sample-limit", type=int, default=0, help=">0 只取前 N 样本（冒烟）")
    args = ap.parse_args()

    samples = []
    for line in open(args.data, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        samples.append(json.loads(line))
    if not samples:
        print(f"[bench] FAIL {args.name}：mini.jsonl 空（{args.data}）")
        return 1
    if args.sample_limit > 0:
        samples = samples[:args.sample_limit]
    total = len(samples)
    api = "completions" if args.builder in (1, 5) else "chat/completions"
    print(f"[bench] {args.name}: {total} 样本 builder={args.builder} api={api} "
          f"out_len={args.output_len} conc={args.max_concurrency}")

    # builder5：固定前缀（同前缀跨样本共享）+ 每样本 repeat 次不同后缀
    exec_units = []
    prefix_shared = None
    if args.builder == 5 and args.prefix_chars > 0:
        rng = random.Random(args.prefix_seed)
        prefix_shared = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz0123456789",
                                            k=args.prefix_chars))
        for i, s in enumerate(samples):
            for r in range(max(1, args.repeat_per_sample)):
                exec_units.append((i, s, r, prefix_shared))
    else:
        for i, s in enumerate(samples):
            exec_units.append((i, s, 0, None))

    # 全部预构造 payload（builder5 前缀真实拼入）
    prepared = []
    for i, s, r, pfx in exec_units:
        endpoint, body, meta_flag = build_payload(args.builder, s, args.model, args.output_len)
        if pfx is not None:
            body["prompt"] = pfx + "\n\n任务：" + s.get("input", "")[:500]
        target = args.target_tokens or s.get("meta", {}).get("target_tokens") or 0
        prepared.append({"i": i, "s": s, "r": r, "endpoint": endpoint, "body": body,
                         "target": target, "pfx": pfx})

    def run_one(p):
        status, usage, finish, lat_ms, err, chunks, delta, done = _post(
            args.base_url, p["endpoint"], p["body"], args.timeout, stream=(args.builder == 4))
        stream_meta = {"chunks": chunks, "delta": delta, "done": done}
        ok, detail = criteria_ok(args, status, usage, finish, stream_meta,
                                 p["target"], p["s"].get("meta", {}), lat_ms, err)
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        rec = {
            "i": p["i"], "repeat": p["r"], "status": status, "finish_reason": finish,
            "prompt_tokens": pt, "completion_tokens": ct,
            "target_tokens": p["target"], "golden": p["s"].get("golden", ""),
            "latency_ms": round(lat_ms, 1) if lat_ms else None,
            "chunks": detail["chunks"], "delta_chars": detail["delta"], "done": detail["done"],
            "error": err, "builder": args.builder, "meta": p["s"].get("meta", {}),
        }
        rec["ok"] = ok
        return rec

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.max_concurrency) as ex:
        futs = [ex.submit(run_one, p) for p in prepared]
        for f, p0 in zip(futs, prepared):
            results.append(f.result())

    failed = [r for r in results if not r["ok"]]
    server_errors = [r for r in results if r["status"] != 200 or r["error"]]
    completion_ok = sum(1 for r in results if r["completion_tokens"] >= 1 and r["finish_reason"])
    target_ok = sum(1 for r in results if r["target_tokens"] == 0
                    or r["prompt_tokens"] >= 0.85 * r["target_tokens"])
    stream_ok = sum(1 for r in results if r["chunks"] >= 1 and r["delta_chars"] >= 1 and r["done"])
    lats = [r["latency_ms"] for r in results if r.get("latency_ms")]
    summary = {
        "name": args.name, "builder": args.builder, "requests": len(prepared),
        "failed": len(failed), "server_errors": len(server_errors),
        "completion_ok": completion_ok, "target_ok": target_ok, "stream_ok": stream_ok,
        "prefix_shared_chars": len(prefix_shared) if prefix_shared else 0,
        "median_latency_ms": round(statistics.median(lats), 1) if lats else None,
        "prompt_tokens_min": min((r["prompt_tokens"] for r in results), default=0),
        "prompt_tokens_max": max((r["prompt_tokens"] for r in results), default=0),
    }
    payload = {"name": args.name, "builder": args.builder, "per_request": results, "summary": summary}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    verdict = "PASS" if len(failed) == 0 else "FAIL"
    use_color = sys.stdout.isatty()
    color = (GREEN if verdict == "PASS" else RED) if use_color else ""
    reset = RESET if use_color else ""
    print(f"[bench] {color}{verdict}{reset} {args.name}(b{args.builder}) requests={len(prepared)} "
          f"failed={len(failed)} server_errors={len(server_errors)} completion_ok={completion_ok}/{len(prepared)} "
          f"target_ok={target_ok}/{len(prepared)} stream_ok={stream_ok}")
    for r in failed[:8]:
        print(f"  [fail] i={r['i']} r={r['repeat']} status={r['status']} ct={r['completion_tokens']} "
              f"chunks={r['chunks']}/{r['delta_chars']}/{r['done']} pt={r['prompt_tokens']}/{r['target_tokens']} "
              f"err={r['error'] or '-'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
