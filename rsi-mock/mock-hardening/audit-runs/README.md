# Audit runs — published evidence

Each subdirectory is one complete run of the v7.2 blind-audit protocol: the harness that produced
the seven tables, the tables themselves, the regression cases, and a report. They are published so
the runs can be reproduced and their evidence ceilings inspected — **not** as defect lists to trust
without rerunning.

| run | subject | gate | findings | notes |
|---|---|---|---|---|
| [`166_v7.2`](166_v7.2/) | `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3` (vllm 0.25.1 / vllm-ascend 0.19.1rc2) — known-buggy test baseline | CLOSED | 13 (8 geometry, 4 sync-window, 1 conservation) | one surface `producer` NA (leaf wait is a no-op, no control possible) |
| [`c48_smg_v7.2`](c48_smg_v7.2/) | `sangfor-vllm-ascend-glm5.2:v0.23.1` (vllm 0.23.0 / vllm-ascend 0.23.0) — production deployment | CLOSED | 2 (conservation) | coverage-fidelity limits documented; see its README before trusting "CLOSED" |

**v8.4 acceptance（强制，无例外）**：`scripts/check_audit_runs.py` 逐个目录检查——有
`gate.json` 的必须 mine-clean 且协议 ≥ v8.4；没有 `gate.json` 的历史运行必须有逐项填满的
`NO_GATE_REASON.md`（`protocol` / `frozen` / `reason` / `superseded-by` 四项）。沉默 = 违规，退出码 1。
CI（`.github/workflows/audit-gate.yml`）每次 push/PR 都以同一脚本把门。

Common contract for both runs:

- `mock-hardening/` must be a sibling of `work/` at the mount root (`/pkg` inside the image).
- The target source tree is mounted read-only at `/vllm-workspace`; a `.git` anywhere in it makes
  `scripts/run_in_image.sh` refuse to run (blind-test discipline).
- The runner uses `--network none` and no devices. Only the hardware leaf is replaced; scheduler,
  worker queues, registries and locks are the production objects.
