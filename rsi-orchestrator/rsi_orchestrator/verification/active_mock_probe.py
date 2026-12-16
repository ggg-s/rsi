#!/usr/bin/env python3
"""Mock-First Active Probing for PR stability verification.

Solves the static-blindspot bottleneck where static LLM review emits `APPROVE (issues=0)`
on subtle dynamic/operator/compiler/distributed PRs, leaving passive `auto_repro` with
`total_triaged = 0`.

Workflow:
1. `classify_probe_targets(changed_paths, diff_text)` inspects the PR's changed Python
   files and diff hunks to detect high-risk dynamic categories:
   - `triton_kernel`: `@triton.jit` kernels or `kernel[grid](...)` launch sites
   - `torch_compile`: `@torch.compile` / `support_torch_compile` / dynamic slicing
   - `kv_cache_boundary`: KV cache / block zeroer / pool worker / tensor iteration
   - `dist_sync`: `torch.distributed.barrier` / collective init / DP synchronization
   - `hardware_config`: `hardware_profile` / `platform.py` / TP-DP-EP limit checks
   - `cann_op_contract`: `torch_npu.npu_*` / `_C_ascend` / CANN buffer APIs
2. `build_active_probe_plan(repo_path, base_sha, head_sha)` extracts the diff & symbols
   and produces concrete probe targets (even when static `issues` is empty).
3. `synthesize_active_probe_script(...)` uses a pluggable synthesizer (or LLM) to emit
   a self-contained `case_script.py` with `run_e2e(phase)` that exercises the modified
   code paths under `rsi-mock` (with `MOCK_TRITON_CONTRACT_GUARD=1`,
   `MOCK_KERNEL_HOSTCHECK=1`, and optional `TRITON_INTERPRET=1`).
4. `inject_confirmed_probes_into_report(report, probe_results)` promotes any `CONFIRMED`
   runtime failure directly into `report["issues"]` and flips `pr_verdict.decision` from
   `APPROVE` to `REQUEST_CHANGES` backed by real execution tracebacks.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from rsi_orchestrator.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR
from typing import Any, Callable

HERE = PROJECT_DIR


_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "triton_kernel",
        ("triton", "kernel"),
        (
            "@triton.jit",
            "triton.language",
            "tl.load",
            "tl.store",
            "tl.constexpr",
            "tl.program_id",
            "tl.arange",
            "triton.autotune",
            "register_warmup",
        ),
    ),
    (
        "torch_compile",
        ("embedding", "compile", "compilation", "graph", "ops/", "capture", "fusion", "pass"),
        (
            "torch.compile",
            "support_torch_compile",
            "mark_dynamic",
            "dynamo",
            "torch._dynamo",
            "torch.library",
            "custom_op",
            "register_fake",
            "aclgraph",
            "cudagraph",
            "piecewise",
            "capture_model",
            "graph_capture",
            "fullgraph",
            "torch.fx",
            "split_ops",
        ),
    ),
    (
        "kv_cache_boundary",
        ("kv_cache", "kv_pool", "pool_worker", "block_table", "worker/v2/utils", "scheduler", "kv_transfer", "cache"),
        (
            "kv_cache",
            "zero_",
            "block_table",
            "prefix_retention",
            "slot_mapping",
            "num_blocks",
            "seq_lens",
            "query_start_loc",
            "attn_metadata",
            "block_size",
            "kv_cache_config",
            "cache_dtype",
            "num_computed_tokens",
        ),
    ),
    (
        "dist_sync",
        ("distributed", "connector", "memcache", "mooncake", "comm", "parallel", "collective", "coordinator"),
        (
            "dist.barrier",
            "torch.distributed.barrier",
            "all_gather",
            "all_reduce",
            "all_to_all",
            "reduce_scatter",
            "broadcast",
            "dp_group",
            "ep_group",
            "tp_group",
            "process_group",
            "world_size",
            "init_process_group",
        ),
    ),
    (
        "hardware_config",
        ("hardware_profile", "platform.py", "device/", "config", "engine", "env"),
        (
            "tensor_parallel",
            "data_parallel",
            "expert_parallel",
            "hardware_profile",
            "soc_version",
            "check_and_update_config",
            "compilation_config",
            "max_model_len",
            "additional_config",
            "parallel_config",
            "quant_config",
            "speculative_config",
            "enforce_eager",
        ),
    ),
    (
        "cann_op_contract",
        ("fused_moe", "mega_moe", "attention", "ops/", "quant", "linear", "layernorm", "rotary", "moe", "norm", "dispatch"),
        (
            "torch_npu.npu_",
            "torch_npu.",
            "_C_ascend",
            "npu_format_cast",
            "FRACTAL_NZ",
            "acl_format",
            "torch.ops.",
            "npu_quant_",
            "npu_grouped_",
            "npu_moe_",
            "npu_rms_norm",
            "npu_rotary_",
            "npu_reshape_and_cache",
            "npu_swiglu",
        ),
    ),
    (
        "tensor_shape_boundary",
        ("model_runner", "worker/", "attention", "quant", "rotary", "sampler", "spec_decode", "layers/", "models/", "lora", "multimodal"),
        (
            ".view(",
            ".reshape(",
            ".transpose(",
            ".permute(",
            ".narrow(",
            ".index_select(",
            ".scatter_",
            ".gather(",
            ".split(",
            ".chunk(",
            ".expand(",
            ".squeeze(",
            ".unsqueeze(",
            "torch.cat(",
            "torch.stack(",
            "F.pad(",
            "stride(",
            "contiguous()",
            "dtype=",
        ),
    ),
)

_DEF_RE = re.compile(r"^\+\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)
_CLASS_RE = re.compile(r"^\+\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\(:]", re.MULTILINE)


def classify_probe_targets(
    changed_paths: list[str],
    diff_text: str = "",
) -> list[dict[str, Any]]:
    """Identify high-risk dynamic/operator probe categories from changed files and diff text."""
    prod_py = [
        p for p in changed_paths
        if p.endswith(".py")
        and not p.startswith("tests/")
        and "/tests/" not in p
        and not Path(p).name.startswith("test_")
    ]
    if not prod_py:
        return []

    lower_diff = diff_text.lower()
    modified_funcs = sorted(set(_DEF_RE.findall(diff_text)))[:16]
    modified_classes = sorted(set(_CLASS_RE.findall(diff_text)))[:12]

    scored_targets: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for category, path_cues, diff_cues in _CATEGORY_RULES:
        matched_files = [p for p in prod_py if any(cue in p.lower() for cue in path_cues)]
        matched_cues = [cue for cue in diff_cues if cue.lower() in lower_diff]
        if matched_files or matched_cues:
            # Explicit Triton kernel files/decorators get top priority so they are never truncated
            # behind broader categories like torch_compile or cann_op_contract.
            triton_boost = (
                1
                if category == "triton_kernel"
                and (
                    any("triton" in p.lower() for p in matched_files)
                    or "@triton.jit" in lower_diff
                    or "triton.language" in lower_diff
                )
                else 0
            )
            score = (
                triton_boost,
                1 if (matched_files and matched_cues) else 0,
                len(matched_files),
                len(matched_cues),
            )
            scored_targets.append((
                score,
                {
                    "category": category,
                    "files": matched_files or prod_py[:4],
                    "matched_cues": matched_cues,
                    "modified_functions": modified_funcs,
                    "modified_classes": modified_classes,
                },
            ))
    scored_targets.sort(key=lambda item: item[0], reverse=True)
    return [target for _, target in scored_targets]


def _git_diff_info(repo_path: Path, base_sha: str, head_sha: str) -> tuple[list[str], str]:
    files_out = subprocess.check_output(
        ["git", "-C", str(repo_path), "diff", "--name-only", f"{base_sha}..{head_sha}"],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.DEVNULL,
    )
    changed_paths = [line.strip() for line in files_out.splitlines() if line.strip()]
    diff_text = subprocess.check_output(
        ["git", "-C", str(repo_path), "diff", "--unified=3", f"{base_sha}..{head_sha}"],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.DEVNULL,
    )
    return changed_paths, diff_text


def build_active_probe_plan(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    *,
    max_targets: int = 3,
) -> dict[str, Any]:
    """Build a Mock-First active probing plan directly from a PR's git diff."""
    changed_paths, diff_text = _git_diff_info(repo_path, base_sha, head_sha)
    targets = classify_probe_targets(changed_paths, diff_text)[:max_targets]
    return {
        "repo_path": str(repo_path),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "changed_paths": changed_paths,
        "targets": targets,
        "diff_excerpt": diff_text[:12000],
    }


CATEGORY_CHECKLISTS: dict[str, tuple[str, ...]] = {
    "triton_kernel": (
        "Check 1 (signature/constexpr): Invoke both primary and fallback kernel launch paths under MOCK_TRITON_CONTRACT_GUARD=1 to verify exact arg count, pointer types, and tl.constexpr parity.",
        "Check 2 (empty/boundary): Run with 0-element tensors, T=1, odd sizes, and negative/out-of-bounds slot indices.",
        "Check 3 (non-contiguous): Pass transposed/sliced non-contiguous tensors to verify stride handling.",
    ),
    "torch_compile": (
        "Check 1 (dynamic shapes): Compile with torch.compile(fn, dynamic=True, backend='eager') on CPU tensors and execute sequentially with T=1, T=7, T=16, T=3.",
        "Check 2 (symbolic slicing): Exercise mark_dynamic / slice / scatter / gather paths where symbolic dims enter indexing or collective bounds.",
        "Check 3 (parallel context): Use `mock_parallel_env` + `mock_forward_context` from `mock_torch_npu.test_fixtures` so distributed/forward metadata never fails with missing attributes.",
    ),
    "kv_cache_boundary": (
        "Check 1 (heterogeneous non-Tensor): Pass tuples/lists mixing torch.Tensor with None, int, and dict metadata.",
        "Check 2 (empty/degenerate): Pass 0-element tensors (e.g. shape (4, 1, 1, 0)) alongside non-empty tensors across multiple layer groups.",
        "Check 3 (block alignment): Test unaligned/mismatched block_sizes and multi-group heterogeneous layouts.",
    ),
    "dist_sync": (
        "Check 1 (symmetric baseline): Verify symmetric multi-rank execution completes with matching collective call counts.",
        "Check 2 (MANDATORY asymmetric init/error failure): Simulate rank 0 succeeding while rank 1 fails/returns non-zero/raises an exception BEFORE reaching `dist.barrier`/collectives (use `run_asymmetric_rank_check` from `mock_torch_npu.test_fixtures`); report CONFIRMED if collective counts diverge.",
        "Check 3 (asymmetric branch/tokens): Simulate rank 0 with non-empty tokens/work and rank 1 with empty/skipped branch to expose conditional collective deadlocks.",
    ),
    "hardware_config": (
        "Check 1 (all profiles x boundary limits): Sweep all supported hardware profiles at boundary limits (limit, limit+1) for TP/DP/EP/model configs.",
        "Check 2 (MANDATORY flat vs nested text_config): Test BOTH flat `hf_config` AND nested multimodal `hf_config.text_config` / `hf_text_config` wrappers (use `make_mock_vllm_config(..., nested_text_config=True)` from `mock_torch_npu.test_fixtures`).",
        "Check 3 (cross-entrypoint parity): Compare sibling validators/profile tables on identical configs and report CONFIRMED on any silent accept/reject disagreement.",
    ),
    "cann_op_contract": (
        "Check 1 (shape/alignment): Run under MOCK_KERNEL_HOSTCHECK=1 with rectangular BF16/FP16 shapes and non-16-aligned dimensions.",
        "Check 2 (dtype/stride): Test mismatched residual/key/value dtypes and non-contiguous strides.",
        "Check 3 (buffer lifecycle): Exercise repeated acquire/share/release handle sequences for size or use-after-release violations.",
        "Check 4 (scale/index/optionality): Test quant scale/bias pairing, negative or out-of-bounds group_list/slot_mapping/expert indices, and omitted/None optional kwargs.",
    ),
    "tensor_shape_boundary": (
        "Check 1 (non-contiguous views): Pass sliced/transposed/permuted non-contiguous views.",
        "Check 2 (edge cardinalities): Test batch/token counts 0, 1, odd, and non-power-of-two.",
        "Check 3 (mixed layouts/dtypes): Test boundary indices and mixed floating/integer dtypes across sibling groups.",
        "Check 4 (broadcast/rank/padding): Exercise rank-1/singleton squeeze-unsqueeze edges, mismatched broadcast dims, and padded vs unpadded token slices.",
    ),
}


def build_active_probe_prompt(plan: dict[str, Any], target: dict[str, Any]) -> str:
    """Construct a focused prompt instructing an LLM synthesizer to emit an adversarial rsi-mock probe."""
    cat = target["category"]
    category_guidance = {
        "triton_kernel": (
            "Test every Triton kernel launch and fallback compiled launch path. "
            "rsi-mock enables MOCK_TRITON_CONTRACT_GUARD=1 (validating arg count/names/tl.constexpr/pointers) "
            "and optionally TRITON_INTERPRET=1 (CPU execution). Try out-of-bounds/negative slots, empty tensors, "
            "and fallback launch paths to expose signature mismatches or missing clamp/mask guards."
        ),
        "torch_compile": (
            "Wrap the modified forward/op call in torch.compile(fn, dynamic=True, backend='eager') using "
            "CPU tensors (device='cpu', NEVER device='npu' inside Dynamo) and run with varying dynamic "
            "token/batch sizes (e.g., T=1, T=7, T=16) to expose ConstraintViolationError or symbolic-shape "
            "slicing failures without triggering 'PyTorch is not linked with support for npu devices'."
        ),
        "kv_cache_boundary": (
            "Exercise the modified KV cache / block utility with heterogeneous/edge inputs: "
            "nested lists/tuples containing non-Tensor metadata (None, int, dict), empty tensors, "
            "and unaligned/boundary block sizes."
        ),
        "dist_sync": (
            "Exercise the modified distributed/DP init or collective path under ASYMMETRIC multi-rank "
            "conditions: simulate at least 2 ranks (e.g., rank 0 vs rank 1 with differing local state, "
            "early-return/error paths, or conditional branches) while recording per-rank call counts to "
            "`dist.barrier` / `all_reduce` / `all_gather` / `broadcast`. If one rank invokes a collective "
            "while another rank skips it, returns early, or raises before reaching it (a rank-asymmetric "
            "deadlock), return `CONFIRMED` with the exact divergent rank call counts."
        ),
        "hardware_config": (
            "Exercise the modified platform/hardware_profile/config validation across ALL supported "
            "hardware profiles and sibling validation entrypoints (e.g., profile table vs platform "
            "check_and_update_config) for identical valid/invalid TP/DP/EP/model combinations. "
            "Assert cross-file policy consistency: if two profiles or sibling validators disagree on "
            "whether the same valid/invalid parallel config is accepted or enforce inconsistent limits "
            "even without raising an exception, return `CONFIRMED` with the exact divergent outputs."
        ),
        "cann_op_contract": (
            "Exercise the modified torch_npu / CANN op or buffer wrapper with MOCK_KERNEL_HOSTCHECK=1 "
            "using rectangular BF16/FP16 shapes, non-16-aligned dims, mismatched dtypes/strides, "
            "and repeated acquire/share/release calls."
        ),
        "tensor_shape_boundary": (
            "Exercise the modified tensor/runtime code with non-contiguous views, varying batch/token sizes "
            "(e.g., 0, 1, odd, non-power-of-two), boundary indices, and mixed dtypes/layouts to expose "
            "shape, stride, alignment, or out-of-bounds failures."
        ),
    }.get(cat, "Exercise the modified functions with adversarial boundary inputs under rsi-mock.")

    checklist = CATEGORY_CHECKLISTS.get(cat, ())
    checklist_block = (
        "Secondary General Checks (run ONLY if directly applicable to the modified function's real contract; "
        "do NOT force irrelevant degenerate inputs):\n"
        + "\n".join(f"- {item}" for item in checklist)
        + "\n\n"
        if checklist
        else ""
    )

    return (
        f"You are writing a Diff-First active probe (`case_script.py`) for category `{cat}`.\n"
        f"Target files: {target['files']}\n"
        f"Modified functions: {target.get('modified_functions', [])}\n"
        f"Modified classes: {target.get('modified_classes', [])}\n"
        "PRIMARY OBJECTIVE (Diff-First):\n"
        "First study the Diff excerpt below and identify the EXACT logic, branch condition, config propagation, "
        "import chain, state transition, or signature contract introduced or changed by this PR. Construct minimal, "
        "realistic production-reachable inputs that directly exercise those exact changed hunks and compare against "
        "the expected invariant. NEVER report synthetic unrelated degenerate edge inputs (e.g. batch=0 / window=0 "
        "when the PR does not touch empty-batch handling) or mock-harness import/attribute gaps as CONFIRMED.\n"
        f"Category Guidance: {category_guidance}\n\n"
        f"{checklist_block}"
        "Standard rsi-mock Fixtures Available (prefer importing these instead of hand-rolling fragile mocks):\n"
        "  `from mock_torch_npu.test_fixtures import MockGroupCoordinator, mock_parallel_env, "
        "mock_forward_context, make_mock_vllm_config, run_asymmetric_rank_check`\n\n"
        "Requirements:\n"
        "1. Define `run_e2e(phase: str) -> dict` returning:\n"
        "   `{'status': 'CONFIRMED' | 'NOT_TRIGGERED', 'detail': str, 'entry': str, 'category': str}`.\n"
        "2. Load target modules defensively: NEVER let a bare top-level `from <pkg>... import ...` crash on "
        "unrelated transitive imports (such as `triton`, C extensions, or sibling modules). Wrap package "
        "imports in `try/except Exception` and fall back to `importlib.util.spec_from_file_location` on "
        "the exact target `.py` file (stubbing only unrelated missing modules in `sys.modules` if needed).\n"
        "3. Return `CONFIRMED` ONLY when the real modified PR code raises an unhandled exception or "
        "violates a concrete contract (TritonContractError, KernelContractError, ConstraintViolationError, "
        "AttributeError, TypeError, ValueError, RuntimeError, KeyError, IndexError, AssertionError) "
        "on a valid/reachable input.\n"
        "4. Return `NOT_TRIGGERED` if the modified code handles all adversarial inputs cleanly.\n"
        "5. In Stage 1 (initial discovery), `fix_patch` is OPTIONAL (set `fix_patch` to `\"\"` if you "
        "want to execute `before_fix` first to observe the exact runtime failure before synthesizing a fix).\n"
        "6. Return JSON: `{\"case_script\": \"...\", \"fix_patch\": \"...\", \"rationale\": \"...\"}`.\n\n"
        f"Diff excerpt:\n```diff\n{plan.get('diff_excerpt', '')[:6000]}\n```\n"
    )


def inject_confirmed_probes_into_report(
    report: dict[str, Any],
    probe_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inject CONFIRMED Mock-First probe results into an rsi-analysis report.

    Preserves zero-FP discipline: only `CONFIRMED` runtime failures mutate `issues`
    and upgrade `pr_verdict.decision` to `REQUEST_CHANGES`.
    """
    updated = copy.deepcopy(report)
    issues = updated.get("issues")
    if not isinstance(issues, list):
        issues = []
        updated["issues"] = issues

    confirmed_ids: list[str] = []
    for idx, res in enumerate(probe_results, 1):
        if str(res.get("status", "")).upper() != "CONFIRMED":
            continue
        iid = res.get("issue_id") or f"M{idx}"
        category = res.get("category") or "active_mock_probe"
        detail = str(res.get("detail") or "Runtime contract/stability violation confirmed by rsi-mock")
        entry = str(res.get("entry") or (res.get("files") or ["unknown"])[0])
        entry_path = entry.split(":", 1)[0].strip() if ":" in entry else entry.strip()
        evidence_paths: list[str] = []
        if entry_path and entry_path != "unknown":
            # Map dotted Python module/symbol entry (e.g. vllm_ascend.utils.fn) to its exact matching file path
            matched_file = None
            if "/" not in entry_path and not entry_path.endswith(".py"):
                parts = entry_path.split(".")
                for cut in range(len(parts), 0, -1):
                    cand_py = "/".join(parts[:cut]) + ".py"
                    cand_init = "/".join(parts[:cut]) + "/__init__.py"
                    for fpath in res.get("files") or []:
                        if fpath == cand_py or fpath == cand_init or fpath.endswith("/" + cand_py):
                            matched_file = fpath
                            break
                    if matched_file:
                        break
            if matched_file:
                evidence_paths.append(matched_file)
            elif "/" in entry_path or entry_path.endswith(".py") or "." in entry_path:
                evidence_paths.append(entry_path)
            else:
                evidence_paths.append(entry_path)
                for fpath in (res.get("files") or [])[:1]:
                    if fpath and fpath not in evidence_paths:
                        evidence_paths.append(fpath)
        else:
            for fpath in res.get("files") or []:
                if fpath and fpath not in evidence_paths:
                    evidence_paths.append(fpath)
        issues.append({
            "id": iid,
            "phase": res.get("phase") or "prefill",
            "status": "supported",
            "attribution": "introduced_by_pr",
            "question": f"Active rsi-mock probe ({category}) on {entry}",
            "observation": detail,
            "decision": f"Confirmed runtime failure in {entry}: {detail}",
            "runtime_verdict": "CONFIRMED",
            "verified_real_bug": True,
            "probe_category": category,
            "evidence": [{"path": p} for p in evidence_paths],
        })
        confirmed_ids.append(iid)

    updated["active_mock_probes"] = probe_results
    if confirmed_ids:
        verdict = updated.get("pr_verdict")
        if not isinstance(verdict, dict):
            verdict = {}
            updated["pr_verdict"] = verdict
        verdict["decision"] = "REQUEST_CHANGES"
        blocking = list(verdict.get("blocking_issue_ids") or [])
        for iid in confirmed_ids:
            if iid not in blocking:
                blocking.append(iid)
        verdict["blocking_issue_ids"] = blocking
        verdict["summary"] = (
            f"Mock-First active probe confirmed {len(confirmed_ids)} runtime stability defect(s): "
            + ", ".join(confirmed_ids)
        )
    return updated


def run_active_probes_with_runner(
    plan: dict[str, Any],
    *,
    synthesizer: Callable[[dict[str, Any], dict[str, Any]], str],
    executor: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Execute Mock-First active probes for each classified target using pluggable synthesizer & executor."""
    results: list[dict[str, Any]] = []
    for idx, target in enumerate(plan.get("targets", []), 1):
        script = synthesizer(plan, target)
        outcome = executor(script, target)
        results.append({
            "issue_id": f"M{idx}",
            "category": target["category"],
            "files": target["files"],
            "status": outcome.get("status", "NOT_TRIGGERED"),
            "detail": outcome.get("detail", ""),
            "entry": outcome.get("entry", (target["files"] or [""])[0]),
        })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mock-First active probe planner for PR diffs")
    parser.add_argument("repo_path", type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--max-targets", type=int, default=3)
    args = parser.parse_args(argv)
    plan = build_active_probe_plan(args.repo_path, args.base, args.ref, max_targets=args.max_targets)
    print(json.dumps({k: v for k, v in plan.items() if k != "diff_excerpt"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
