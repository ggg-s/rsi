# e2e/ — E2E 触发用例资产

本目录存放**可复跑的 E2E 用例**与索引。用例按被测目标分目录：

```
e2e/
  manifest.tsv          # 总索引（一行一个用例；字段见下）
  CASE_TEMPLATE.md      # 用例元数据模板（入库必填）
  cases/<target>/<id>/  # 用例脚本、配置、期望读数
  runner.py             # 统一 runner（读 manifest，一行复跑，指纹不匹配标 STALE）
  lint.py               # 入库门（缺触发条件/控制组/观测量/指纹即拒绝）
```

## manifest.tsv 字段

| 字段 | 含义 | 示例 |
|---|---|---|
| `case_id` | 唯一 id | `166-r1-prefix-hit` |
| `target` | 被测目标 | `166_v7.2` / `c48_smg_v7.2` |
| `finding` | 对应发现 id | `R1` / `C48-001` |
| `level` | L1 请求级 / L2 行为级 / L3 内容级 / L4 可执行分析 | `L1` |
| `entry` | 驱动入口（L1 必须 `http:`，L4 必须 `analysis:`） | `http:/v1/completions` / `analysis:config_data.py` |
| `trigger_conditions` | 进入条件（谓词，分号分隔） | `n_groups>1;cpu_prefix_hit;len%128==0` |
| `expected_symptom` | 期望后果 | `http_5xx+IndexError` |
| `control` | 控制组做法 | `ratio_aware_fixture` |
| `observe` | 观测点 | `http;log;ledger;hit_len` |
| `verdict` | 最近一次实测结论 | `CONFIRMED` |
| `fingerprint` | 环境指纹 | `img=...;vllm=0.25.1;asc=0.19.1rc2;torch=2.10.0+cpu` |
| `rerun` | 一行复跑命令 | `bash cases/166/r1/run.sh` |
| `last_run` | 最近运行日期 | `2026-11-19` |
| `notes` | 局限/备注 | `L2 fallback: no NPU` |

## 规则

1. **指纹不匹配 = STALE**：runner 先比对镜像/版本/部署形态，不匹配就输出 `STALE` 而不是 PASS/GREEN。
2. **缺控制组不许入库**：lint 会拒绝没有 `control` 的用例（NA 类用例除外，需写 `control=NA:<理由>`）。
3. **用例只依赖本目录**：不得引用本机绝对路径作为唯一来源；路径通过环境变量覆盖。
4. **用例必须自清理**：容器 `--rm`、/dev/shm 段、端口全部回收。

## 与审计运行件的关系

E2E 用例是审计结论的**下游证据**：审计运行在 `audit-runs/<target>/`，E2E 用例在
`e2e/cases/<target>/`，两边通过 `finding` id 交叉引用。方法论见 `docs/05_E2E_TRIGGER_PLAYBOOK.md`。
汇总结果与影响面见 `e2e/REPORT_E2E_TRIGGER.md`（判据、环境指纹、逐条后果、局限）。
