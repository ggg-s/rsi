# NO_GATE_REASON — c48_smg_v7.2

- protocol: v7.2 (predates machine-readable gate.json, introduced in v8.1)
- frozen: 2026-11-19
- reason: 冻结的 C48-SMG 生产镜像审计产物；证据是 `REPORT_C48_SMG.md` + `work/` 下的表格、日志与 C48-001/002/003 记录。该轮运行时尚无 `gate.json`，产物不得追溯改写。
- superseded-by: 需按 v8.3 协议重跑后才可作为验收证据；重跑前仅作历史记录引用，见 `docs/08_RETRO_v1_to_v82.md` §2

本文件由 `scripts/check_audit_runs.py` 强制要求：目录里没有 `gate.json` 就必须有这份逐项声明，沉默视为不合格。
