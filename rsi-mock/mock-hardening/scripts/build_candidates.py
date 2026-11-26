#!/usr/bin/env python3
"""A3：把 A2 结构性候选 × coverage 交叉 → 行级三态表（task #441）。

输入：
  - _c48smg_artifacts/map/scan_candidates.tsv（A2，6667 条结构性候选）
  - _c48smg_artifacts/coverage/up009_c_cov.json（C48-SMG 实测，2250 文件）
  - _c48smg_artifacts/coverage/up009_c_cov_branch.tsv（分支级，可选用）
输出：
  - _c48smg_artifacts/map/candidates.tsv
    列：family  file  line  kind  state  role  snippet
    state ∈ {COVERED(已跑到), PUSH(该逼), N_A(机械不可达), UNLOADED(模块未加载=弱N_A)}
    role = C48-SMG 执行链文件角色（从 alignment_matrix 家族归属推导）
判据（照 50-52 §2 + 50-51 §8.5 对抗修正）：
  - COVERED = coverage 里该行 executed
  - PUSH     = 该行在 coverage 的 missing，且文件属于 C48-SMG 关键执行链角色
  - N_A      = 该行 missing 且角色为结构性不可达（如 kernel 侧/CUDA/未启用组件），附机械理由
  - UNLOADED = 行所在文件不在 coverage files 里（该模块根本没被 C48-SMG 加载）
可复算：python3 scripts/build_candidates.py
"""
import json
import os

# 输入可被 env 覆盖（B2 期静态快照 → 每轮 fresh cov 回灌，阶段1 #457）：
#   COV_JSON=<新 cov.json> CAND_OUT=<新 candidates.tsv> python3 scripts/build_candidates.py
from _repo_paths import mock_repo

# ★产物路径按 mock 仓根推导（不写死本机绝对路径），env 仍可覆盖
_ART = os.path.join(str(mock_repo()), "_c48smg_artifacts")
COV = os.environ.get("COV_JSON", os.path.join(_ART, "coverage/up009_c_cov.json"))
SCAN = os.environ.get("SCAN_TSV", os.path.join(_ART, "map/scan_candidates.tsv"))
OUT = os.environ.get("CAND_OUT", os.path.join(_ART, "map/candidates.tsv"))

# role 关键词：文件路径命中 → (role, 家族偏置)
ROLE_RULES = [
    ("kv_transfer/mooncake", "KV-Mooncake", "AB"),
    ("kv_pool/ascend_store", "KV-AscendStore", "AB"),
    ("v1/simple_kv_offload", "offload", "AE"),
    ("simple_cpu_offload", "offload", "AE"),
    ("kv_connector", "KV-connector", "ABCE"),
    ("pool_worker", "KV-pool", "AB"),
    ("v1/scheduler", "scheduler", "ACD"),
    ("v1/engine", "engine-sched", "ACD"),
    ("worker", "worker", "ABDE"),
    ("model_executor/models/deepseek", "model-ds", "AE"),
    ("model_executor/models/glm", "model-glm", "AE"),
    ("v1/worker/block_table", "block_table", "A"),
    ("compilation", "compilation", "E"),
    ("processor", "processor", "CE"),
    ("entrypoints", "entrypoints", "C"),
    ("config", "config", "CE"),
    ("platforms", "platform", "E"),
    ("tool_parsers", "tool-parser", "B"),
    ("lora", "lora", "E"),
    ("benchmarks", "bench", "C"),
    ("model_executor/models/qwen", "model-qwen", "E"),
    ("spec_decode", "spec", "AC"),
    ("distributed", "distributed", "AB"),
]

# 结构性不可达（机械 N/A）关键词：这些文件/组件在 C48-SMG 下不加载或不可达
NA_KW = [
    "cuda", "cu_", "cudagraph", "flashinfer", "triton_", "vllm_flash_attn",
    "rocm", "hip", "xpu", "tpu", "mps", "openvino", "oneapi", "tensorrt",
    "moe_align_block_size", "quant_utils", "models/phi", "models/gpt2",
    # ★2026-10-22（B2 回灌后）：eplb = 组件级开关未启用（ascend_config.eplb_config.dynamic_eplb
    #   =False + expert_map_path=None ⟹ model_runner_v1.py:512 eplb_enable=False；C48-SMG 启动无
    #   eplb 参数），与 cuda/未启用组件同类 ⟹ 归 N_A（#450 NS-10，98 条假 PUSH）
    "eplb",
]


def family_priority(fam: str) -> int:
    return {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}.get(fam[0], 9)


COV_PATHS = {
    "mock_910b/vllm_src": "/mock_910b/vllm_src",
    "mock_910b/vllm_ascend_src": "/mock_910b/vllm_ascend_src",
}


def cov_key(fpath: str) -> str | None:
    """本机路径 → coverage 容器路径键（/mock_910b/... 形态）。"""
    if fpath in COVFILE_INDEX:
        return fpath
    marker = "mock_910b/"
    idx = fpath.find(marker)
    if idx >= 0:
        return "/" + fpath[idx:]
    return fpath


COVFILE_INDEX: set[str] = set()


def main():
    cov = json.load(open(COV))
    files = cov.get("files", {})
    global COVFILE_INDEX
    COVFILE_INDEX = set(files.keys())

    scan_rows = []
    with open(SCAN) as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                scan_rows.append((p[0], int(p[1]), p[2], p[3]))

    # 只保留 vllm / vllm_ascend 源码（剔除 mock_packages 自身）
    out = []
    fam_counter = {}
    n_covered = n_push = n_na = n_unloaded = 0

    for fpath, line, kind, snip in scan_rows:
        if "mock_packages" in fpath or "/tests/" in fpath:
            continue
        # 家族偏置：kind → 优先家族
        if kind == "B-except":
            fam = "B"
        elif kind == "B-thread":
            fam = "B"
        elif kind == "E-close":
            fam = "E"
        elif kind == "A-":
            fam = "A"
        else:
            fam = "A"

        # 文件角色
        role = "generic"
        for kw, r, _fb in ROLE_RULES:
            if kw in fpath:
                role = r
                break

        # coverage 状态
        ck = cov_key(fpath)
        state = "UNLOADED"
        reason = "模块未加载（C48-SMG 下该文件不在执行链）"
        if ck in files:
            finfo = files[ck]
            exec_lines = set(finfo.get("executed_lines", []) or [])
            missing = set(finfo.get("missing_lines", []) or [])
            if line in exec_lines:
                state = "COVERED"
                reason = ""
            elif line in missing:
                # 结构性 N/A 判定
                if any(k in fpath for k in NA_KW):
                    state = "N_A"
                    reason = f"结构性不可达：{'/'.join(k for k in NA_KW if k in fpath)}"
                elif role in ("KV-Mooncake", "KV-AscendStore", "offload", "block_table", "scheduler"):
                    state = "PUSH"
                    reason = "该逼：关键执行链 missing 行"
                else:
                    state = "PUSH"
                    reason = "该逼：外部请求可达候选"
            else:
                # "覆盖记录无此行"也过 NA_KW：命中结构性关键词的行（如 vllm 主仓
                # distributed/eplb，enable_expert_parallel=False 默认未启用，parallel.py:154/465）
                # 不因"无记录"而误判 PUSH（2026-10-22 B2 回灌后补，NS-10 收尾）
                if any(k in fpath for k in NA_KW):
                    state = "N_A"
                    reason = f"结构性不可达：{'/'.join(k for k in NA_KW if k in fpath)}"
                else:
                    state = "PUSH"
                    reason = "覆盖记录无此行（防御性该逼）"

        # UNLOADED 里，若明显是 C48-SMG 关键角色却未加载 → 弱 N_A（不是 PUSH，因无覆盖依据）
        if state == "PUSH":
            n_push += 1
        elif state == "COVERED":
            n_covered += 1
        elif state == "N_A":
            n_na += 1
        else:
            n_unloaded += 1

        fam_counter[fam] = fam_counter.get(fam, 0) + 1
        out.append((fam, fpath, line, kind, state, role, reason, snip))

    # 排序：家族优先级 → state（PUSH 优先）→ 文件 → 行
    out.sort(key=lambda r: (family_priority(r[0]), 0 if r[4] == "PUSH" else 1, r[1], r[2]))

    with open(OUT, "w") as f:
        f.write("family\tfile\tline\tkind\tstate\trole\treason\tsnippet\n")
        for r in out:
            f.write("\t".join(str(x) for x in r) + "\n")

    print(f"输出: {OUT}")
    print(f"总候选: {len(out)}")
    print(f"  COVERED(已跑到): {n_covered}")
    print(f"  PUSH(该逼): {n_push}")
    print(f"  N_A(机械不可达): {n_na}")
    print(f"  UNLOADED(模块未加载): {n_unloaded}")
    from collections import Counter
    print("按家族:", dict(Counter(r[0] for r in out)))
    print("按state·家族 PUSH 分布:", dict(Counter((r[0], r[4]) for r in out if r[4] == "PUSH")))


if __name__ == "__main__":
    main()
