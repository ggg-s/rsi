# refuted-guards (R6 / R8 / R10)

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R6 / R8 / R10 |
| level | L4（可执行分析；manifest 落 L2，因 `e2e/lint.py` 的 LEVELS={L1,L2,L3}） |
| entry | analysis:regression |
| fingerprint | img=sha256:08278eb1f656;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;tp=1;eager;6-groups |

## 进入条件（谓词）

1. R6：对**真实** `BlockPool.free_blocks` 批量释放一个 owned CPU block；邻居块保持不属于本请求（第三方槽）。探针入口 `work/stage5_gate.py` 的 `cpu_block_free_batch`。
2. R8：同一 scheduler/worker 上两个请求 A/B 交错推进（P=256，total=1024，decode_step=4），事件表与在飞 pin 表都推进到终态。
3. R10：store 在飞时触发 preempt flush；refs 应为 2→1→0，账本应保留已存页，下一次 poll 应回收 pending。

## 控制组

- R6 控制组：同一次 `free_blocks` 同时释放 owned **+ 邻居**；探针必须对该“多释放”给出 RED（敏感性反证）。读数：`sensitivity control (free owned+neighbour): RED as required`。
- R8 控制组：ratio-aware consumer + flush-scan 的同构运行（`D_store_1_control` / `D_store_2_control_flush`）；读数 `committed A/B=7,7`（ratio-aware）与 `8,8`（flush-scan），且 `event_table_consistent=true`，证明事件表在**正确**消费者下也不会丢项/重复。
- R10 控制组：无在飞 store 时 flush（`control_no_inflight`）；`pending` 终值 0、`freed=true`，与实验组同向。

## 观测点

| 观测点 | 期望症状（假设成立时） | 实测读数 |
|---|---|---|
| R6 ownership：`changed` 集合 | 假设成立 ⇒ `changed` 含第三方槽（`assert_only` FAIL） | `owned=['blk1']`, `changed=['blk1']` ⇒ `assert_only(owned): PASS` |
| R6 敏感性控制 | 假设成立 ⇒ 多释放也不报（探针不可信） | `RED as required`（探针确有区分度） |
| R6 companion `handle_after_flush.py` | （非 R6 判据） | `M45_complete_after_free_resurrection=CONFIRMED`, `control_ok=true`（属 R7/M45，**不得**当 R6 GREEN） |
| R8 事件表 | 假设成立 ⇒ `event_table_consistent=false` 或 `unattributed_completions>0` | stock/ratio-aware/flush 三档均 `event_table_consistent=true`, `unattributed_completions=0` |
| R8 终值一致性 | 假设成立 ⇒ 在飞 pin 表终值 ≠ 事件表 | `completed_g0_per_req_final` = A2/B2（stock）、A7/B7（ratio-aware）、A8/B8（flush），与各自事件表一致；`single_wild_pointer=REFUTED` |
| R10 refs 轨迹 | 假设成立 ⇒ flush 后 refs 不降或永久泄漏 | `refs_after_flush={1:1,2:1}` → `refs_after_next_poll={1:0,2:0}` |
| R10 账本与残留 | 假设成立 ⇒ `ledger<2` 或 `pending>0` | `ledger_after_resume_window=2`, `pending_after_next_poll=0`, `verdict=CONFIRMED_OK` |

## 结论

- verdict: REFUTED
- impact: 三条假设均**否证成立**（不是“功能正常”）：R6 批量释放只动 owned 槽，第三方槽隔离成立；R8 跨步累积在事件表与在飞 pin 表终值一致，无丢项/重复处理；R10 preempt flush 未丢已存页，refs 2→1→0 且账本保留 2，非泄漏。
- 局限：
  - 三探针均为**审计镜像内的 Python 级**控制（日志显示 `C(host) 未加载，回落 C1`），未下沉到 C++/硬件层；R6 的 `cpu_block_free_batch` 已是真实 `BlockPool.free_blocks` 路径。
  - `stage5_gate.py` 整盘输出还含**与本三假设无关**的 findings（GEOMETRY VIOLATED、SYNC_SURFACES、CONSERVATION partial_skip）；R6 只取 `<<<FILE:OWNERSHIP>>>` 段，其余不得混入本用例判据。
  - `handle_after_flush.py` 的输出是 M45（resurrection）CONFIRMED，不是 R6；它只是 166 REPORT R6 行列出的 companion，故单独存证、不参与 R6 判决。

## 复跑

```bash
bash e2e/cases/166_v7.2/refuted-guards/run.sh
```

只调用既有审计脚本（`concurrent_two_requests.py` / `store_preempt_flush_ok.py` / `handle_after_flush.py` / `stage5_gate.py`），不改脚本本体；经 `ssh -J root@127.0.0.1:19922 root@192.168.7.185` 与既有 `run_in_image.sh` 口径执行，不启停任何 vllm 服务。证据落在 `evidence/guard_{r6,r8,r10}.txt`。
