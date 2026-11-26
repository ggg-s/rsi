"""Generic audit executor (real-object assembly + witnesses + ladder).

See docs/04_AUDIT_EXECUTOR.md.  This package deliberately knows no
particular defect; callers supply the model geometry and the probes.
"""
from hardening.audit.harness import (  # noqa: F401
    BLOCK_SIZE_DEFAULT, OffloadFixture, alloc_group_blocks,
    apply_platform_patch, build_offload_fixture,
    build_raw_config, cdiv, cpu_free, hash_ready, make_request,
    make_sched_output, page_bytes, register_specs, reset_request_counter,
    sim_load_complete, sim_store_complete, unwrap, vllm_config,
)
from hardening.audit.ladder import CaseRecord, Ladder  # noqa: F401
from hardening.audit.matrix import (  # noqa: F401
    CallOrderWitness, ConservationProbe, FlushWindowProbe, FlushWindowResult,
    PhaseMatrix, barrier_surfaces, granularity_vertices, logical_block_tokens,
    public_lifecycle,
)
from hardening.audit.gate import (  # noqa: F401
    DATA_PATH_ROLES, LIFECYCLE_PHASES, NUMERIC_DOMAIN_PHASES,
    NUMERIC_DOMAIN_VERTICES, STATE_OWNERS, AggregationProbe, AllocatorWitness,
    AuditGate, ClaimLedger, GeometryProbe, GeometryRow, HandleLifetimeProbe,
    HopLedger, LatentHazard, LatentLedger, LifetimeResult, OwnershipWitness,
    PhaseGate, RiskLedger, RiskSpec, ScenarioLedger, SeamProbe, SeamRow,
    StateOwner, StateOwnerLedger, ThresholdLedger, Witness, lifecycle_phases,
    numeric_domain_vertices, phase_domain, phase_quantum, phase_role,
    phase_vertices,
)
from hardening.audit.obligations import (  # noqa: F401
    FIXED, OPEN, REFUTED, RISK_CONFIRMED, RISK_EXEC, RISK_NA, RISK_REFUTED,
    RISK_VERDICTS, ClaimRow, RiskRow, ThresholdSpec, ThresholdRow,
)
from . import entries  # noqa: F401
from hardening.audit.witness import (  # noqa: F401
    CounterWitness, DelayLeaf, env_witness, owner_isolation_check, patched,
    require_distinct, run_control_group, snapshot_bytes,
)

__all__ = [
    "BLOCK_SIZE_DEFAULT", "OffloadFixture", "alloc_group_blocks",
    "apply_platform_patch", "build_offload_fixture", "build_raw_config", "cdiv", "cpu_free",
    "hash_ready", "reset_request_counter",
    "make_request", "make_sched_output", "page_bytes", "register_specs",
    "sim_load_complete", "sim_store_complete", "unwrap", "vllm_config",
    "CaseRecord", "Ladder",
    "CallOrderWitness", "ConservationProbe", "FlushWindowProbe",
    "FlushWindowResult", "PhaseMatrix", "barrier_surfaces",
    "granularity_vertices", "logical_block_tokens", "public_lifecycle",
    "DATA_PATH_ROLES", "LIFECYCLE_PHASES", "NUMERIC_DOMAIN_PHASES",
    "NUMERIC_DOMAIN_VERTICES", "STATE_OWNERS", "StateOwner",
    "StateOwnerLedger", "AuditGate", "GeometryProbe",
    "GeometryRow",
    "HandleLifetimeProbe", "HopLedger", "LifetimeResult", "OwnershipWitness",
    "PhaseGate", "SeamProbe", "SeamRow", "AggregationProbe",
    "LatentHazard", "LatentLedger", "entries",
    "ScenarioLedger", "ThresholdLedger", "ThresholdSpec", "ClaimLedger",
    "RiskLedger", "RiskSpec", "RiskRow",
    "RISK_EXEC", "RISK_CONFIRMED", "RISK_REFUTED", "RISK_NA", "RISK_VERDICTS",
    "Witness", "AllocatorWitness",
    "FIXED", "REFUTED", "OPEN", "ClaimRow", "ThresholdRow",
    "lifecycle_phases", "phase_domain", "phase_quantum",
    "numeric_domain_vertices", "phase_role", "phase_vertices",
    "CounterWitness", "DelayLeaf", "env_witness", "owner_isolation_check",
    "patched", "require_distinct", "run_control_group", "snapshot_bytes",
]
