"""Seed verified probe: EP/DP MoE comm-method selection divergence under skipped DP coordination.

Uses reusable `mock_dist_fixtures` (`make_vllm_config`, `make_ascend_config`, `patch_attrs`)
and includes a causal control check (`capture_size=400` clears divergence).
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace


def _bootstrap_mock():
    try:
        import mock_bootstrap

        mock_bootstrap.install()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] mock_bootstrap unavailable: {exc}", file=sys.stderr)


def run_probe(phase: str = "before_fix") -> dict:
    _bootstrap_mock()

    import vllm_ascend.ascend_forward_context as afc
    from vllm_ascend.device.hardware_profile import MoECommPolicy
    from rsi_analysis.verification.mock_dist_fixtures import (
        make_ascend_config,
        make_vllm_config,
        patch_attrs,
    )

    def _select_pair(capture_size: int):
        cfg = make_vllm_config(
            dp_size=8,
            tp_size=2,
            pp_size=1,
            enable_expert_parallel=True,
            max_num_batched_tokens=400,
            capture_sizes=[1, 2, 4, 8, 16, 32, 64, 96, 128, capture_size],
            num_experts=256,
            num_experts_per_tok=8,
        )
        ep_group = SimpleNamespace(world_size=16, rank_in_group=0, device_group=None)
        ascend_cfg = make_ascend_config(enable_fused_mc2=0, enable_prefill_mc2=False)
        with patch_attrs(
            afc,
            get_ep_group=lambda *a, **k: ep_group,
            is_moe_model=lambda *a, **k: True,
            get_ascend_config=lambda *a, **k: ascend_cfg,
            use_cann_megamoe=lambda *a, **k: False,
            get_current_hardware_profile=lambda *a, **k: SimpleNamespace(
                moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE
            ),
            _mc2_tokens_capacity=None,
        ):
            afc.set_mc2_tokens_capacity(cfg, max_num_reqs=32, uniform_decode_query_len=6)
            capacity = afc.get_mc2_tokens_capacity()
            active = afc.select_moe_comm_method(400, cfg)
            idle = afc.select_moe_comm_method(6, cfg)
        return capacity, active, idle

    capacity, active, idle = _select_pair(capture_size=384)
    diverged = active != idle

    ctl_capacity, ctl_active, ctl_idle = _select_pair(capture_size=400)
    control_diverged = ctl_active != ctl_idle

    detail = (
        f"mc2_tokens_capacity={capacity} (capture_size=384 vs max_num_batched_tokens=400); "
        f"num_tokens=400 -> {getattr(active, 'name', active)}; "
        f"num_tokens=6 -> {getattr(idle, 'name', idle)}; "
        f"control(capture=400 -> capacity={ctl_capacity}): "
        f"{getattr(ctl_active, 'name', ctl_active)} vs {getattr(ctl_idle, 'name', ctl_idle)} "
        f"(diverged={control_diverged})"
    )
    return {
        "status": "CONFIRMED" if (diverged and not control_diverged) else "NOT_TRIGGERED",
        "detail": detail,
        "entry": "vllm_ascend.ascend_forward_context.select_moe_comm_method",
        "observed": {
            "mc2_tokens_capacity": capacity,
            "active_rank_comm": getattr(active, "name", str(active)),
            "idle_rank_comm": getattr(idle, "name", str(idle)),
            "diverged": diverged,
            "control_capacity": ctl_capacity,
            "control_diverged": control_diverged,
        },
        "expected": "same MoE comm implementation across the EP group",
    }


def run_e2e(phase: str = "before_fix") -> dict:
    return run_probe(phase)


if __name__ == "__main__":
    result = run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    raise SystemExit(0 if result["status"] == "CONFIRMED" else 1)
