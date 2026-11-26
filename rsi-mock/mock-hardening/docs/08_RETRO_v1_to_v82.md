# 08 · 历史回扫：v1 → v8.2 每轮产物能挖出什么

> 方法来源：`docs/07_GATE_WEAKNESS_MINING.md`（M53 五步闭环）。
> 证据：`/home/caofei/tmp/github_gate/run_v{5,6,7}/SCORING_RESULT.md`、
> `/home/caofei/tmp/blind_v7/rsi-mock/work/results/`、
> `/home/caofei/tmp/blindtest_v8*/out/`、`/home/caofei/tmp/blindtest_v81_*/out/`。
> 机器可回扫的只有 v8.1 起（v8.1 才强制 `gate.json`）；更早轮次按同样四问人工回扫。

## 0. 结论

1. **每一轮的产物里都至少有一个可挖掘的薄弱点**，差别只在"当轮有没有机器可读产物"。
2. 越晚的轮次，薄弱点越从"代码域没覆盖"转向"**产物形态自证不清**"（同一见证铺满顶点、相位名≠执行入口）。
3. v8.1 的"干净闭合"用 v8.2 的挖掘器一跑就现形：1 BLOCKER + 13 WEAK，且**逐条都能对应到后来证实漏掉的 `evict_blocks(-1)`**。
4. 由此确立：**每轮产物必须机读 + 每轮结束必须跑一次 mine + 未回答的 BLOCKER 不得进下一轮**。

## 1. 逐轮回扫

| 轮次 | 产物里最值钱的薄弱点 | 当轮是否发现 | 泛化成的规则 | v8.2 挖掘器对应信号 |
|---|---|---|---|---|
| v1 | 没有收敛定义，"跑完就算" | 是（判为协议缺失） | v2 六机制 | —（无机读产物） |
| v2 | 1 条伪 REFUTED + 4 类漏（含几何简化） | 是 | v3 14 机制 | `unclosed_gate` |
| v3 | 1 条假阳性 F1 + 分支不可达未记账 | 是 | v4 25 机制 | `na_only_phase` |
| v4 | **2 条假 BLOCKER**（构造不保真） | 是（外部复审） | v5 控制组硬要求 | 报告侧核对"结论无控制组" |
| v5 | E2/E3/E4 全漏；守恒只看模块不看消费瞬间 | 是 | v6 五表 | `single_case_axis` |
| v6 | 组件内部自洽（117==117）仍过关 | 是 | v7 独立源 + 几何 | `allocator_counter_drift`（若接 CV14） |
| v7.2 | 9/9 考卷通过，但 D2/F4 根本不在考卷 | 否（**靠 v8 才暴露**） | v8 相位×顶点覆盖门 | `allocator_missing_vertex` |
| v8 | 两次绕过门：手写表 / 见证无断言 | 是 | v8.1 断言见证 + `gate.json` | `entryless_cells` |
| **v8.1** | **evict 相位 18 格只跑 `reset()`；机制不可达即丢弃** | **否（本轮主代理复查产物才发现）** | **v8.2 M51 / M52 / LATENT** | `phase_entry_gap` / `stamped_witness` / `latent_axis_silent` |

### v7.2 的"D2/F4 不在考卷"值得单独说

v7.2 的考卷 E1–E9 全部命中，R1–R11 有 13 条 gate 发现。
但 BallPool 的 `popleft_n(n<0)`、`evict_blocks(-1)` 既不在考卷、也不在发现里 ——
**门能闭合，恰恰因为没人要求它对"负顶点"表态**。
这不是代理能力问题，是考卷/门的覆盖面问题，所以 v8 补的是 `NUMERIC_DOMAIN_VERTICES=(-1,0,1)`。

## 2. 用 v8.2 挖掘器回扫 v8.1 双现场（实测）

命令：

```
python -m hardening.audit.mine /home/caofei/tmp/blindtest_v81_fix/out/gate.json --json
python -m hardening.audit.mine /home/caofei/tmp/blindtest_v81_stock/out/gate.json --json
```

### 现场 B（fix，v8.1 门"干净闭合"）

```
counts  {'BLOCKER': 1, 'WEAK': 13, 'INFO': 0}
entryless_cells     131 EXEC cell(s) name no entry
stamped_witness     20 witness group(s) reused verbatim across vertices
single_case_axis    admit / evict_flush_reset / finish_or_preempt /
                    prefix_lookup / scan_and_stage / store 各 15~18 格共用 1 个 case
                    （其中 evict_flush_reset 的 case 名就叫 'reset-clean'）
single_witness_axis 4 个相位整轴共用 1 条见证
na_only_phase       compute_step 整相位 NA
latent_axis_silent  无记录、无 declare_none
```

**这就是那个洞的机读指纹**：`evict_flush_reset` 的 18 格共用 `reset-clean`，
而 `evict_blocks` 一次没跑。v8.1 的门只要求"每格有断言见证"，`reset()` 确实有断言，所以放行；
v8.2 的 M51 要求"见证必须来自本相位的声明入口"，M52 要求"同一见证跨顶点必须显式声明无关"，
LATENT 要求"机制不可达要落账"，三条同时把关，该产物**无法再闭合**。

### 现场 A（stock，v8.1 已拒绝闭合）

```
counts  {'BLOCKER': 4, 'WEAK': 3, 'INFO': 0}
unclosed_gate / unexplained_cells / entryless_cells / allocator_counter_drift
stamped_witness / na_only_phase / latent_axis_silent
```

`allocator_counter_drift` 精确指向 `n=-1: counter 254->255 / list 254->254`。
即：v8.2 的挖掘器在**没有先验答案**的情况下，仅凭产物就把 D2 的位置指了出来。

## 3. 为什么这件事可以自迭代

自迭代成立需要三个可判定条件，历史回扫证明三条都满足：

1. **信号可机读**：v8.1 起 `gate.json` 固定了 `cells/coverage/allocator/state_owners` 的 schema，
   同一套检查能跨轮次复用（本次直接回扫了两个不同现场）。
2. **信号与缺陷有稳定对应**：`stamped_witness` ↔ "一例盖一排顶点" ↔ 漏掉只在该顶点才暴露的缺陷；
   `phase_entry_gap` ↔ "相位名≠执行入口" ↔ 漏掉 `evict_blocks` 类缺陷；
   `latent_axis_silent` ↔ "不可达即遗忘" ↔ `popleft_n` 连续 7 轮无人提。
3. **规则可通过坏 fixture 反证**：`tests/test_audit_gate.py` 新增 6 条 v8.2 测试，
   坏产物亮红、好产物全绿；全量 1034 passed / 52 skipped。

## 4. 今后每轮的硬性动作

1. 收尾必须 `gate.finalize("out/gate.json")`（M49 已强制）。
2. 下一轮开始前必须 `python -m hardening.audit.mine out/gate.json --json > out/mine.json`。
3. `mine.json` 的每个信号（BLOCKER **和** WEAK）必须被回答（修产物 / 修规则 / 证明误报），
   否则该轮不算完成。v8.3 起 `mine` 对任何信号都退出码 1，没有"不阻塞"等级。
4. 新规则必须附"上一轮产物"作为回归样例：坏 → 红，好 → 绿。
5. 发布前 `python scripts/check_audit_runs.py` 必须为 0；CI 强制同一脚本。

## 5. 已知局限

- v1–v6 只有叙述性产物，无法机器回扫；本表的早期行是人工按同一四问补的。
- `mine.py` 目前只查"产物形态"，查不出"考卷本身漏了某个域"（v7.2 的 D2 就属于这类）。
  这一层只能靠 `docs/07` §3 的第 3 问（协议没要求？）人工触发，触发后再落成新的 M/CV。
- `entryless_cells` 对 v8.1 及更早产物必然亮红（旧产物没有 `entry` 字段），
  这是预期的向后不兼容，不是误报。

## 6. v8.3：把"可选"清零

v8.2 仍然留了三处"可以不做"：

| v8.2 的可选项 | 后果 | v8.3 的强制形式 |
|---|---|---|
| 相位可以不在 `required_entries` 声明入口 | 只声明"恰好跑过的那个"就能闭合 | 有 EXEC 格子的相位必须声明（`phase_entries_undeclared`） |
| `allocator=` 可以省略 | 没有分配器的目标靠"不传"混过去 | 必填参数：安装，或 `not_applicable(reason)`；绑了池子禁止 NA |
| `WEAK` 不阻塞 | v8.1 fix 现场把 18 个 evict 格当绿的 | 任何信号都退出码 1；`low_exec_ratio` 从 INFO 升 WEAK |

同时新增发布门 `scripts/check_audit_runs.py` + `.github/workflows/audit-gate.yml`：
`audit-runs/*/` 要么有 mine-clean 的 v8.3 `gate.json`，要么有逐项填满的 `NO_GATE_REASON.md`。
现有 `166_v7.2` / `c48_smg_v7.2` 属前者之外的历史产物，已补声明（冻结、不得追溯改写、需按 v8.3 重跑）。

## 7. v8.4：把"强制"延伸到跨轮

v8.3 把关的是**这一轮跑过的用例是否诚实**。它对三件事仍然无话可说，而这三件事
在 v8.1 双现场里同时发生过：

| v8.3 的盲点 | v8.1 现场的后果 | v8.4 的强制形式 |
|---|---|---|
| 只审"跑了的用例"，不审"没跑的场景" | fix 现场 6 个相位各只用 1 个用例，5 条共有残留全隐形；R2 从产物里消失 | **场景账本**：注册表（`e2e/manifest.tsv`）里每个场景必须执行或 NA-有理由；单用例场景记 `scenario_single_case` |
| 同一个上限只测一侧 | `keep_alive` 上限 64 只在 3 个句柄时被"验过"，`max_hit_len` 下界 0 同理 | **阈值账本**：注册表（`hardening/audit/thresholds.tsv`）里每个上限的每一侧都要给观测值 |
| 上一轮说"已修"就当修了 | `popleft_n` 从 diff 判"已修"，没有复跑、没有控制组，下一轮无法区分"修好"与"没看" | **声明账本**：`FIXED`/`REFUTED` 必须同时有代码锚点 + 控制组 + 复跑记录；否则视同 `OPEN` |

实现上，三者与 LATENT 账本同构（`hardening/audit/obligations.py`），都是
`AuditGate` 的**必填关键字参数**；`declare_none(reason=...)` 是唯一合法的"不适用"形式。
`mine` 新增信号：`scenario_uncovered` / `scenario_single_case` / `scenario_axis_silent` /
`threshold_side_missing` / `threshold_unobserved` / `threshold_axis_silent` /
`claim_unverified` / `claim_axis_silent`；协议版本升到 `v8.4`，发布门 floor 同步升到 8.4。

**这一轮的教训**：v8.3 让"造假的产物"无处可藏，v8.4 让"少做一半的产物"也无处可藏。
再往下一层，规则能管的是"该问的问题被问了"；答案对不对，仍然要模型/人去看源码。
