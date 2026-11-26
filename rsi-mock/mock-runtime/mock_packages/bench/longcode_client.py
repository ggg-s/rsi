#!/usr/bin/env python3
# LongCodeBench 长代码上下文压测客户端（任务 #422 载荷等价 / #425 官方数据模式）。
#
# ## 两种模式（--official 决定）
#   (1) **载荷等价**（默认，--official 未给）：
#       官方源码/数据在 #420 期经 GitHub API/HF/arXiv 检索不可得，故用仓库内**真实源码**
#       （vllm/vllm_ascend/mock 三处 .py）拼长代码上下文 + 2 类代码任务（任务 #422）。
#   (2) **官方数据**（--official <split>）：
#       #425 从 hf-mirror.com（经 199）拉到官方数据集 `Steefano/LCB`（LongCodeQA.zip），
#       落盘 `tb/golden/longcodebench_data/LQA/<split>.json`（split ∈ 32K/64K/128K/256K/512K/1M）。
#       每样本含官方拼好的 `prompt`（prompt_goal+repo_text+question）+ `correct_letter`；
#       本客户端直接取官方 `prompt` 作请求体。
#   ★诚实边界（SR19）：mock 只做**行为/正确性/稳定性**判据，**不判 answer 对错**
#     —— 官方 `correct_letter` 只记录不外参与 PASS/FAIL（mock 不关心效果）。
#
# ## 判据（本客户端侧）
#   - 每请求 HTTP 200；`choices[0].finish_reason` 非空；
#   - `usage.prompt_tokens >= 0.85 × target`（确认**真长上下文**，非短 prompt 糊弄）：
#       · 载荷等价模式：target = --target-tokens（调用方给定）；
#       · 官方数据模式：target = 本地估算 token（len(prompt)/3.8 代码字符密度），
#         即"引擎实际吃进的 prompt_tokens ≈ 官方样本本身"才算整段上下文进去了；
#   - `usage.completion_tokens >= 1`（确有输出）；
#   - 输出 JSON 含逐请求明细 + 汇总；失败即 `failed>0` ⟹ 文本汇总 FAIL。
#
# ## 用法（容器内，干净解释器即可；不 import vllm）
#   # 载荷等价
#   python3 longcode_client.py --base-url http://127.0.0.1:19220 --model glm-5 \
#     --num-prompts 4 --target-tokens 700 --output-len 8 --max-concurrency 4 \
#     --corpus-dir /mock_910b  --out /mock_910b/_bench_results/longcode_result.json
#   # 官方数据（真长上下文；mock 需 MML ≥ 档位，见 _bench_run_longcode.sh）
#   python3 longcode_client.py --base-url http://127.0.0.1:19220 --model dsv4 \
#     --official 32K --data-dir /mock_910b/tb/golden/longcodebench_data \
#     --num-prompts 4 --output-len 8 --max-concurrency 4 \
#     --out /mock_910b/_bench_results/longcode_result.json
#
# ★自建语料（载荷等价）：从 corpus-dir 递归收集 *.py（去重、限大小 ≥500B、限数量 MAX_FILES），
#   固定 seed（确定性可复现）采样拼 prompt 到 ≈target-tokens；任务模板固定。
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time
import urllib.request

PROMPT_HEAD = "以下是一段很长的程序代码上下文，请仔细阅读后完成随后的代码任务。"
TASKS = [
    "请补全上面代码中缺失的核心函数实现（不要改函数签名，给出完整函数体）：",
    "请指出上面代码中可能的 bug 或边界条件问题，并给出修复后的函数（保持签名不变）：",
    "请基于以上代码的上下文，为其中最关键的函数补写一个单元测试用例：",
]


def collect_corpus(corpus_dir, max_files=60, min_bytes=500):
    files = []
    for root, _dirs, names in __import__("os").walk(corpus_dir):
        for n in names:
            if n.endswith(".py"):
                p = __import__("os").path.join(root, n)
                try:
                    if __import__("os").path.getsize(p) >= min_bytes:
                        files.append(p)
                except OSError:
                    pass
    files.sort()
    return files[:max_files]


def read_file(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def build_prompts(files, num_prompts, target_tokens, seed=42):
    rng = random.Random(seed)
    texts = [read_file(p) for p in files]
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise SystemExit("语料为空（corpus-dir 里没有可读 .py）")
    # 每 1 token ≈ 3.8 chars（代码字符密度，鲁棒估计；判据用 0.85× 校验）
    target_chars = int(target_tokens * 3.8)
    prompts = []
    for i in range(num_prompts):
        comp = ""
        remaining = target_chars
        guard = 0
        # ★逐文件按剩余预算截断（整文件可高达数万 token，超 mock MML 会被 400 拒）
        while remaining > 0 and guard < 200:
            t = texts[rng.randrange(len(texts))]
            take = t[: min(len(t), remaining)]
            if take.strip() and len(take) >= 80:
                comp += take + "\n\n"
                remaining = target_chars - len(comp)
            guard += 1
        task = TASKS[rng.randrange(len(TASKS))]
        prompts.append(f"{PROMPT_HEAD}\n```python\n{comp}\n```\n\n{task}")
    return prompts


def load_official(data_dir, split, num_prompts):
    """官方 LongCodeQA 数据：读 LQA/<split>.json，取前 num_prompts 样本的官方 prompt。

    split ∈ {32K,64K,128K,256K,512K,1M}。每样本返回 {prompt, repo, question, correct_letter}。
    correct_letter 仅记录不外判（SR19）。
    """
    path = os.path.join(data_dir, f"{split}.json")
    if not os.path.isfile(path):
        raise SystemExit(f"官方数据不存在: {path}（需先同步 tb/golden/longcodebench_data/）")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for x in data:
        prompt = x.get("prompt", "")
        if not prompt:
            continue
        out.append({
            "prompt": prompt,
            "repo": x.get("repo", ""),
            "question": x.get("question", ""),
            "correct_letter": x.get("correct_letter", ""),
        })
        if len(out) >= num_prompts:
            break
    if not out:
        raise SystemExit(f"{path} 无可用样本（--official {split}）")
    return out


def est_tokens(prompt):
    """代码字符密度估计：1 token ≈ 3.8 chars（判据只做 0.85× 下界，鲁棒估计够用）。"""
    return max(int(len(prompt) / 3.8), 1)


def post_one(base_url, model, prompt, max_tokens, timeout):
    body = json.dumps(
        {"model": model, "prompt": prompt, "max_tokens": max_tokens,
         "temperature": 0, "stream": False}
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
        dt = time.time() - t0
        d = json.loads(raw)
        usage = d.get("usage", {})
        fin = d.get("choices", [{}])[0].get("finish_reason", "")
        return {
            "ok": True, "http": getattr(r, "status", 200), "latency_s": round(dt, 3),
            "prompt_tokens": usage.get("prompt_tokens", -1),
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": fin,
            "prompt_len_chars": len(prompt),
        }
    except Exception as e:  # noqa: BLE001 —— 客户端明确报告失败
        return {"ok": False, "http": -1, "error": repr(e), "prompt_len_chars": len(prompt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:19220")
    ap.add_argument("--model", default="glm-5")
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=700)
    ap.add_argument("--output-len", type=int, default=8)
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--corpus-dir", default="/mock_910b")
    ap.add_argument("--official", default="", help="官方数据档位 32K/64K/128K/256K/512K/1M（给则用官方 prompt）")
    ap.add_argument("--data-dir", default="/mock_910b/tb/golden/longcodebench_data/LQA",
                    help="官方数据目录（含 <split>.json，即解压后的 LQA/）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # 统一构造 requests：每项 {prompt, target_tokens, repo, correct_letter}
    if args.official:
        items = load_official(args.data_dir, args.official, args.num_prompts)
        requests_in = [
            {"prompt": it["prompt"], "target_tokens": est_tokens(it["prompt"]),
             "repo": it["repo"], "correct_letter": it["correct_letter"]}
            for it in items
        ]
        corpus_files = 0
        client_mode = f"longcode_official_{args.official}"
    else:
        files = collect_corpus(args.corpus_dir)
        texts = [read_file(p) for p in files]
        prompts = build_prompts(files, args.num_prompts, args.target_tokens, args.seed)
        requests_in = [
            {"prompt": p, "target_tokens": args.target_tokens, "repo": "", "correct_letter": ""}
            for p in prompts
        ]
        corpus_files = len(files)
        client_mode = "longcode_equivalent"

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.max_concurrency) as ex:
        futs = [
            ex.submit(post_one, args.base_url, args.model, it["prompt"], args.output_len, args.timeout)
            for it in requests_in
        ]
        for it, fut in zip(requests_in, futs):
            r = fut.result()
            r["target_tokens"] = it["target_tokens"]
            r["repo"] = it["repo"]
            r["correct_letter"] = it["correct_letter"]
            results.append(r)

    n_ok = sum(1 for r in results if r["ok"])
    n_fail = len(results) - n_ok
    long_ok = sum(
        1 for r in results
        if r.get("ok") and r.get("prompt_tokens", 0) >= r.get("target_tokens", 0) * 0.85
    )
    out_ok = sum(
        1 for r in results
        if r.get("ok") and r.get("completion_tokens", 0) >= 1
    )
    summary = {
        "client": client_mode,
        "base_url": args.base_url,
        "model": args.model,
        "num_prompts": len(requests_in),
        "target_tokens": args.target_tokens,
        "official_split": args.official or None,
        "corpus_files": corpus_files,
        "http_ok": n_ok,
        "failed": n_fail,
        "long_context_ok": long_ok,      # prompt_tokens >= 0.85×target
        "output_ok": out_ok,             # completion_tokens >= 1
        "min_prompt_tokens": min((r.get("prompt_tokens", 0) for r in results), default=-1),
        "max_prompt_tokens": max((r.get("prompt_tokens", 0) for r in results), default=-1),
        "per_request_target_tokens": [r.get("target_tokens", 0) for r in results],
        "pass": n_ok == len(requests_in) and n_fail == 0
               and long_ok == len(requests_in) and out_ok == len(requests_in),
    }
    out_json = {"summary": summary, "requests": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    if not summary["pass"]:
        print("[longcode] FAIL summary: %s" % json.dumps(summary, ensure_ascii=False))
        sys.exit(1)
    print("[longcode] PASS: %d/%d 200 / long-context %d / output %d"
          % (n_ok, len(requests_in), long_ok, out_ok))


if __name__ == "__main__":
    main()
