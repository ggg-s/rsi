#!/usr/bin/env python3
"""从集群采集的 start.sh / run_dp_template.sh 提取真实推理参数并归类。

用法：python3 analyze_startsh_params.py <_startsh 目录>
输出：stdout 一份参数差分表（按配置族分组）。
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

# 关注的 vllm serve 参数（长选项）——出现在命令行里
VLLM_OPTS = [
    "max-model-len", "max-num-batched-tokens", "max-num-seqs",
    "tensor-parallel-size", "pipeline-parallel-size", "data-parallel-size",
    "gpu-memory-utilization", "enable-expert-parallel", "enable-chunked-prefill",
    "enable-prefix-caching", "enforce-eager", "quantization", "kv-transfer-config",
    "speculative-config", "additional-config", "served-model-name", "seed",
    "safetensors-load-strategy", "enable-auto-tool-choice", "tool-call-parser",
    "reasoning-parser", "profiler-config", "compilation-config", "async-scheduling",
    "block-size", "num-gpu-blocks-override",
]
# 关注的 export env
ENV_KEYS = [
    "VLLM_PP_LAYER_PARTITION", "VLLM_ASCEND_ENABLE_FUSED_MC2", "VLLM_ASCEND_APPLY_DSV4_PATCH",
    "VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "HCCL_BUFFSIZE", "HCCL_OP_EXPANSION_MODE",
    "HCCL_INTRA_ROCE_ENABLE", "ASCEND_RT_VISIBLE_DEVICES", "PYTORCH_NPU_ALLOC_CONF",
    "CPU_AFFINITY_CONF", "VLLM_USE_V1", "MOONCAKE_CONFIG_PATH",
]


def norm_val(v: str) -> str:
    v = v.strip().strip("'\"")
    return v


def parse_one(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    out: dict = {}
    # 1) 行内的 --opt value 或 --opt 'value'（可能跨多个连续行）
    #    先把续行（\ 结尾）拼起来
    joined = re.sub(r"\\\s*\n\s*", " ", txt)
    for opt in VLLM_OPTS:
        m = re.search(r"--" + re.escape(opt) + r"(?:[=\s]+)('([^']*)'|\"([^\"]*)\"|([^\s\\]+))?", joined)
        if m:
            val = m.group(2) or m.group(3) or m.group(4)
            out["--" + opt] = norm_val(val) if val else "(flag)"
    # 2) export ENV=value
    for k in ENV_KEYS:
        m = re.search(r"export\s+" + re.escape(k) + r"=(.*)", txt)
        if m:
            out[k] = norm_val(m.group(1).split("#")[0])
    return out


def family(name: str) -> str:
    """归配置族：取实验目录名（去 _start.sh/_run_dp_template.sh 后缀与子配置后缀）。"""
    base = re.sub(r"_(start|run_dp_template|run_node|run_role|prepare|run|pull)\.sh$", "", name)
    return base


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    files = sorted(d.glob("*run_dp_template.sh")) + sorted(d.glob("_top_*.sh"))
    print(f"扫描 {len(files)} 个模板文件\n")

    by_family = defaultdict(list)
    for f in files:
        p = parse_one(f)
        if p:
            by_family[family(f.name)].append((f.name, p))

    for fam in sorted(by_family):
        entries = by_family[fam]
        print(f"===== {fam} ({len(entries)} files) =====")
        # 打印首个文件的参数（同族通常一致）
        _, p0 = entries[0]
        for k in VLLM_OPTS:
            kk = "--" + k
            if kk in p0:
                print(f"  {kk:34s} = {p0[kk]}")
        for k in ENV_KEYS:
            if k in p0:
                print(f"  {k:34s} = {p0[k]}")
        # 标出同族内取值是否不同
        diff_keys = []
        for kk in set().union(*[set(p) for _, p in entries]):
            vals = {p.get(kk) for _, p in entries if kk in p}
            if len(vals) > 1:
                diff_keys.append((kk, vals))
        if diff_keys:
            print("  ★同族内取值有差异:")
            for kk, vals in diff_keys:
                print(f"      {kk} → {sorted(v for v in vals if v is not None)}")
        print()


if __name__ == "__main__":
    main()
