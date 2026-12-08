"""CV9: Cross-Rank Collective Parity Ledger & Verifier (`mock_hcom.collective_parity`).

Why this exists:
    In real distributed execution (HCCL / NCCL / MPI), every rank in a
    communication group MUST invoke the same sequence of collective primitives
    in lockstep. Any per-rank divergence (e.g. one rank executing `ALLTOALL`
    while another executes `MC2` `npu_moe_distribute_dispatch`, or an asymmetric
    `if` branch skipping an `all_reduce` on idle DP ranks) causes an immediate
    device-side deadlock until timeout (e.g. 204s / 507011).

    In CPU mock (`rsi-mock`), MoE MC2 ops return zero tensors locally without
    entering cross-process communication, so diverging ranks return HTTP 200 in
    0.1s unless audited. Rather than faking a 204s sleep or synthetic error
    codes, CV9 follows the same side-channel ledger paradigm as CV4 (HCCL group
    lifecycle) and CV7 (KV geometry):
      1. Each rank records its ordered collective op sequence `(group, step,
         comm_family, op)` to an in-memory buffer and, when
         `MOCK_COLLECTIVE_PARITY_DIR` is set, to a per-rank JSONL file.
      2. `verify_collective_parity(...)` compares sequences across all ranks in
         each `(group, step)` and reports `COLLECTIVE_ASYMMETRY` in milliseconds
         whenever op counts or op families diverge.

Zero overhead when disabled (neither `MOCK_COLLECTIVE_PARITY_DIR` nor explicit
in-memory recording is active). Engine-agnostic (vLLM, vLLM-Ascend, SGLang).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

_LOCK = threading.Lock()
_IN_MEMORY_ENABLED = False
_EVENTS: list[dict[str, Any]] = []
_CURRENT_STEP = 0
_INSTALLED = False

_DIST_COLLECTIVE_OPS = (
    "all_reduce",
    "all_gather",
    "all_gather_into_tensor",
    "reduce_scatter",
    "reduce_scatter_tensor",
    "all_to_all",
    "all_to_all_single",
    "broadcast",
    "barrier",
)

_NPU_MOE_COLLECTIVE_OPS = (
    "npu_moe_distribute_dispatch",
    "npu_moe_distribute_dispatch_v2",
    "npu_moe_distribute_combine",
    "npu_moe_distribute_combine_v2",
)


def parity_dir() -> Path | None:
    raw = os.environ.get("MOCK_COLLECTIVE_PARITY_DIR", "").strip()
    return Path(raw) if raw else None


def is_active() -> bool:
    return _IN_MEMORY_ENABLED or bool(os.environ.get("MOCK_COLLECTIVE_PARITY_DIR", "").strip())


def enable_in_memory(enabled: bool = True) -> None:
    global _IN_MEMORY_ENABLED
    _IN_MEMORY_ENABLED = bool(enabled)


def reset_events() -> None:
    global _CURRENT_STEP
    with _LOCK:
        _EVENTS.clear()
        _CURRENT_STEP = 0


def get_events() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_EVENTS)


def advance_step(step: int | None = None) -> int:
    global _CURRENT_STEP
    with _LOCK:
        if step is None:
            _CURRENT_STEP += 1
        else:
            _CURRENT_STEP = int(step)
        return _CURRENT_STEP


@contextmanager
def step_scope(step: int):
    global _CURRENT_STEP
    with _LOCK:
        prev = _CURRENT_STEP
        _CURRENT_STEP = int(step)
    try:
        yield
    finally:
        with _LOCK:
            _CURRENT_STEP = prev


def normalize_comm_family(op_name: str) -> str:
    low = str(op_name or "").strip().lower()
    if "moe_distribute_dispatch" in low:
        return "MC2_DISPATCH"
    if "moe_distribute_combine" in low:
        return "MC2_COMBINE"
    if low.startswith("all_to_all"):
        return "ALLTOALL"
    if low.startswith("all_reduce"):
        return "ALL_REDUCE"
    if low.startswith("all_gather"):
        return "ALL_GATHER"
    if low.startswith("reduce_scatter"):
        return "REDUCE_SCATTER"
    if low == "broadcast":
        return "BROADCAST"
    if low == "barrier":
        return "BARRIER"
    return low.upper() or "UNKNOWN"


def _infer_rank_and_world() -> tuple[int, int]:
    rank_env = os.environ.get("RANK") or os.environ.get("LOCAL_RANK")
    world_env = os.environ.get("WORLD_SIZE")
    rank = int(rank_env) if rank_env and rank_env.lstrip("-").isdigit() else 0
    world = int(world_env) if world_env and world_env.isdigit() else 1
    try:
        dist = sys.modules.get("torch.distributed")
        if dist is not None and hasattr(dist, "is_initialized") and dist.is_initialized():
            rank = int(dist.get_rank())
            world = int(dist.get_world_size())
    except Exception:  # noqa: BLE001
        pass
    return rank, world


def _resolve_group_label(group: Any, default: str = "world") -> str:
    if group is None:
        return default
    if isinstance(group, str) and group.strip():
        return group.strip()
    for attr in ("group_name", "unique_name", "name"):
        val = getattr(group, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def _first_tensor_meta(args: tuple, kwargs: dict) -> tuple[list[int] | None, str | None]:
    for obj in (*args, *kwargs.values()):
        shape = getattr(obj, "shape", None)
        dtype = getattr(obj, "dtype", None)
        if shape is not None and dtype is not None:
            try:
                return [int(x) for x in tuple(shape)], str(dtype)
            except Exception:  # noqa: BLE001
                return None, None
    return None, None


def record_collective(
    op_name: str,
    *,
    group: Any = None,
    rank: int | None = None,
    world_size: int | None = None,
    step: int | None = None,
    shape: list[int] | None = None,
    dtype: str | None = None,
    default_group: str = "world",
) -> dict[str, Any] | None:
    """Record a single collective invocation for CV9 parity auditing."""
    if not is_active():
        return None
    if rank is None or world_size is None:
        inf_rank, inf_world = _infer_rank_and_world()
        rank = inf_rank if rank is None else int(rank)
        world_size = inf_world if world_size is None else int(world_size)
    with _LOCK:
        eff_step = _CURRENT_STEP if step is None else int(step)
    event: dict[str, Any] = {
        "rank": int(rank),
        "world_size": int(world_size),
        "pid": os.getpid(),
        "step": eff_step,
        "group": _resolve_group_label(group, default=default_group),
        "op": str(op_name),
        "comm_family": normalize_comm_family(op_name),
        "shape": shape,
        "dtype": dtype,
        "ts": time.time(),
    }
    if _IN_MEMORY_ENABLED:
        with _LOCK:
            _EVENTS.append(event)
    pdir = parity_dir()
    if pdir is not None:
        try:
            pdir.mkdir(parents=True, exist_ok=True)
            out_file = pdir / f"rank_{event['rank']}_pid_{event['pid']}.jsonl"
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass
    return event


def _is_torch_compiling() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    comp = getattr(torch_mod, "compiler", None)
    if comp is not None and hasattr(comp, "is_compiling"):
        try:
            return bool(comp.is_compiling())
        except Exception:  # noqa: BLE001
            return False
    return False


def install() -> None:
    """Idempotently wrap `torch.distributed` and `torch_npu` MoE collective ops for CV9."""
    global _INSTALLED
    if _INSTALLED:
        return

    # Layer A: torch.distributed collective primitives
    try:
        import torch.distributed as dist

        for op_name in _DIST_COLLECTIVE_OPS:
            orig = getattr(dist, op_name, None)
            if orig is None or not callable(orig) or getattr(orig, "_mock_cv9_wrapped", False):
                continue

            def _make_dist_wrapper(orig_fn, name):
                def _wrapped(*args, **kwargs):
                    if is_active() and not _is_torch_compiling():
                        grp = kwargs.get("group")
                        shape, dtype = _first_tensor_meta(args, kwargs)
                        record_collective(name, group=grp, shape=shape, dtype=dtype, default_group="world")
                    return orig_fn(*args, **kwargs)

                _wrapped._mock_cv9_wrapped = True  # type: ignore[attr-defined]
                _wrapped._mock_orig = orig_fn  # type: ignore[attr-defined]
                return _wrapped

            setattr(dist, op_name, _make_dist_wrapper(orig, op_name))
    except Exception:  # noqa: BLE001 - torch.distributed unavailable in bare env
        pass

    # Layer B: torch_npu MoE MC2 collective ops
    try:
        tn = sys.modules.get("torch_npu")
        if tn is not None:
            for op_name in _NPU_MOE_COLLECTIVE_OPS:
                orig = getattr(tn, op_name, None)
                if orig is None or not callable(orig) or getattr(orig, "_mock_cv9_wrapped", False):
                    continue

                def _make_npu_wrapper(orig_fn, name):
                    def _wrapped(*args, **kwargs):
                        if is_active() and not _is_torch_compiling():
                            grp = kwargs.get("group_ep") or kwargs.get("group") or "ep"
                            shape, dtype = _first_tensor_meta(args, kwargs)
                            record_collective(name, group=grp, shape=shape, dtype=dtype, default_group="ep")
                        return orig_fn(*args, **kwargs)

                    _wrapped._mock_cv9_wrapped = True  # type: ignore[attr-defined]
                    _wrapped._mock_orig = orig_fn  # type: ignore[attr-defined]
                    return _wrapped

                setattr(tn, op_name, _make_npu_wrapper(orig, op_name))
    except Exception:  # noqa: BLE001
        pass

    _INSTALLED = True


def load_events_from_dir(ledger_dir: Path | str) -> list[dict[str, Any]]:
    root = Path(ledger_dir)
    events: list[dict[str, Any]] = []
    if not root.is_dir():
        return events
    for fp in sorted(root.glob("rank_*.jsonl")):
        try:
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    events.append(obj)
        except (OSError, json.JSONDecodeError):
            continue
    return events


def verify_collective_parity(
    source: Path | str | Iterable[dict[str, Any]],
    *,
    group_by_step: bool = True,
    ignore_ops: Iterable[str] = (),
) -> dict[str, Any]:
    """Compare collective op sequences across ranks for every `(group, step)`.

    Returns a structured verdict:
      - `PARITY_OK`: all observed ranks in every group/step executed identical
        collective families in identical order.
      - `COLLECTIVE_ASYMMETRY`: at least one `(group, step)` diverged in op
        count or collective family sequence (guaranteed deadlock on real HCCL/NCCL).
      - `NO_MULTI_RANK_DATA`: fewer than 2 distinct ranks observed in any group.
    """
    if isinstance(source, (Path, str)):
        events = load_events_from_dir(source)
    else:
        events = list(source)

    ignored = {str(x).strip().lower() for x in ignore_ops if x}
    filtered = [e for e in events if str(e.get("op") or "").lower() not in ignored]

    buckets: dict[tuple[str, int], dict[int, list[str]]] = {}
    all_ranks: set[int] = set()
    for ev in filtered:
        rk = int(ev.get("rank", 0))
        grp = str(ev.get("group") or "world")
        st = int(ev.get("step", 0)) if group_by_step else 0
        fam = str(ev.get("comm_family") or normalize_comm_family(str(ev.get("op") or "")))
        all_ranks.add(rk)
        buckets.setdefault((grp, st), {}).setdefault(rk, []).append(fam)

    mismatches: list[dict[str, Any]] = []
    multi_rank_buckets = 0
    for (grp, st), by_rank in sorted(buckets.items()):
        if len(by_rank) < 2:
            continue
        multi_rank_buckets += 1
        ordered_ranks = sorted(by_rank)
        ref_rank = ordered_ranks[0]
        ref_seq = by_rank[ref_rank]
        diverged = any(by_rank[r] != ref_seq for r in ordered_ranks[1:])
        if not diverged:
            continue
        counts_differ = len({len(by_rank[r]) for r in ordered_ranks}) > 1
        families_differ = len({tuple(sorted(set(by_rank[r]))) for r in ordered_ranks}) > 1
        if families_differ:
            kind = "OP_SEQUENCE_MISMATCH"
        elif counts_differ:
            kind = "OP_COUNT_MISMATCH"
        else:
            kind = "OP_ORDER_MISMATCH"
        seqs = {str(r): by_rank[r] for r in ordered_ranks}
        mismatches.append({
            "kind": kind,
            "group": grp,
            "step": st,
            "sequences_by_rank": seqs,
            "detail": (
                f"group={grp} step={st} {kind}: "
                + ", ".join(f"rank{r}={by_rank[r]}" for r in ordered_ranks)
            ),
        })

    if multi_rank_buckets == 0:
        return {
            "passed": True,
            "verdict": "NO_MULTI_RANK_DATA",
            "ranks_observed": sorted(all_ranks),
            "buckets_checked": 0,
            "mismatches": [],
        }

    return {
        "passed": len(mismatches) == 0,
        "verdict": "PARITY_OK" if not mismatches else "COLLECTIVE_ASYMMETRY",
        "ranks_observed": sorted(all_ranks),
        "buckets_checked": multi_rank_buckets,
        "mismatches": mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="CV9: Verify cross-rank collective parity from mock_hcom ledger dir")
    parser.add_argument("ledger_dir", type=Path, help="Directory containing rank_*.jsonl files")
    parser.add_argument("--no-step-grouping", action="store_true", help="Compare entire per-rank sequences without step buckets")
    args = parser.parse_args(argv)
    res = verify_collective_parity(args.ledger_dir, group_by_step=not args.no_step_grouping)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
