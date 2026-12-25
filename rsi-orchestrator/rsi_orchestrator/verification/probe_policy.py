"""Choose probe targets independently of execution and verdict handling."""
from typing import Any


def rank_probe_targets(prod_py, lower_diff, modified_funcs, modified_classes, rules):
    scored_targets: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for category, path_cues, diff_cues in rules:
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
