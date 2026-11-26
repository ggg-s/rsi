# 07 · 门薄弱点挖掘（Gate Weakness Mining, M53）

> 适用：每一轮盲测审计**结束后**、下一轮开始**前**。
> 目的：把"这次是人恰好看出来了"变成"每次都会自动被问一遍"。
> 工具：`python -m hardening.audit.mine <gate.json> --json`
> 结论落点：`out/mine.json` + 下一轮规则候选表。
>
> **v8.5：本协议没有"可选项"。** 一旦产物必须全查、`mine` 必须每轮跑、
> 任何信号都必须被回答、发布前 `scripts/check_audit_runs.py` 必须绿、CI 必须过。
> 只有两种合法状态：做到，或按 NA 纪律给出可核查理由并记入产物。

## 0. 为什么需要它

v1→v8.1 的每一轮都出现了同一种模式：

> 规则变严 → 这一轮"过了" → 下一轮换个代理（或换个现场）→ 又漏了。
> 漏的方式几乎总是**旧规则管不到的那一类产物形态**，而不是"代理太笨"。

v8.1 是最干净的例证：它强制"每格要有断言见证"，于是 fix 现场 146 格全绿；
但那一轮 `evict_flush_reset` 的 18 个顶点共用同一个 `reset()` 测试，
`evict_blocks(-1)` 从没被执行。**门看的是"有没有见证"，没看"见证是不是这个相位的操作"。**

这类洞不能靠"下轮更努力"解决，必须靠**对产物做一次结构化体检**。

## 1. 每轮结束后必须分析的五类产物

| 产物 | 看什么 | 典型薄弱信号 |
|---|---|---|
| `gate.json` → `phases.cells` | 每格的 `entry / case / witness / vertex / vertex_invariant` | 同一 case/witness 铺满顶点轴；EXEC 格没写 entry |
| `gate.json` → `phases.required_entries` | 相位声明的入口是否都有 EXEC 格 | 相位名是 evict，执行的是 reset |
| `gate.json` → `allocator.ledger` | 顶点 -1/0/1 是否出现；`counter_after` vs `list_len_after` | 负顶点缺失；计数与链表分叉 |
| `gate.json` → `state_owners` | 每个 owner 是否绑定 internal law 或带 trigger_count 的 NA | 未绑定且无 NA 理由 |
| `gate.json` → `latent` | 机制成立但不可达的项有没有落账 | 空账本且无 `declare_none(reason)` |
| `REPORT.md` | CONFIRMED/REFUTED/NA 与 gate 红格是否一一对应 | 报告有结论、产物无对应行；或相反 |
| 控制组记录（md5/mutation/restore） | 每条 CONFIRMED 是否有可区分控制组 | "确认"没有控制组 = 未证明 |

机器能查的前六项由 `mine.py` 输出；最后一项（控制组）由主代理核对 REPORT。

## 2. 工具输出怎么读

```
$ python -m hardening.audit.mine out/gate.json
out/gate.json  protocol=v8.5  {'BLOCKER': 0, 'WEAK': 2, 'INFO': 0}
  [BLOCKER] phase_entry_gap   phases.evict_flush_reset: declared entry 'evict_blocks' has no EXEC cell ...
  [WEAK   ] stamped_witness   phases.cells: 20 witness group(s) reused verbatim across vertices ...
```

**退出码：只要有任何信号（BLOCKER 或 WEAK）→ 1；零信号才 0。**
没有任何等级是"建议"：带信号的产物不允许进入下一轮，也不允许当作验收证据。
每一项都必须在 `out/mine.json` 里被回答：改产物，或写成可核查的"为什么这条合法"。

### 信号 → 规则类别的映射

| 信号 | 严重度 | 说明 | 落成 |
|---|---|---|---|
| `unclosed_gate` / `unexplained_cells` | BLOCKER | 门没闭合 | 无（必须修证据） |
| `phase_entry_gap` / `entryless_cells` / `phase_entries_undeclared` | BLOCKER | 相位名 ≠ 执行入口／相位未声明入口 | **M51** |
| `allocator_undeclared` / `allocator_excused_but_bound` | BLOCKER | 分配器未声明 / 绑了池子却声明 NA | **M50** |
| `allocator_empty_ledger` / `allocator_missing_vertex` / `allocator_counter_drift` | BLOCKER | 分配器守恒缺口 | **M50 / CV14** |
| `owners_missing` | BLOCKER | 状态 owner 未绑定 | **M48** |
| `stamped_witness` | WEAK | 同一见证铺满顶点 | **M52** |
| `single_case_axis` / `single_witness_axis` | WEAK | 一例盖一排顶点 | M52 / 执行器 probe |
| `na_only_phase` | WEAK | 整相位全 NA | 执行器 probe（要证明真的到不了） |
| `latent_axis_silent` | WEAK | 不可达机制未落账 | **LATENT 账本** |
| `low_exec_ratio` | WEAK | 执行率低 | 相位集是否过度声明 |

所有等级都必须回答；分 BLOCKER/WEAK 只是为了让回答时的优先级一眼可见，不是放行等级。

## 3. 五步闭环（每轮固定执行）

1. **采**：跑完审计，确保 `gate.json` + `REPORT.md` + 控制组记录齐全。
2. **挖**：`python -m hardening.audit.mine out/gate.json --json > out/mine.json`。
   退出码非 0 = 本轮未完成，不得进入第 3 步之后的下一次审计。
3. **归因**：对每一个信号（WEAK 与 BLOCKER 同等必须回答），回答：
   - 是**目标代码**的缺陷？→ 进 REPORT 的 CONFIRMED/REFUTED，附控制组。
   - 是**执行器**没做到？→ 记 probe backlog（要什么探针、凭什么可达）。
   - 是**协议**没要求？→ 进入第 4 步。
4. **最小泛化 + 反证**：新规则（M/CV/probe）必须同时满足三条，缺一不立：
   - **跨现场**：至少在两个不同的目标/轮次产物上都会触发（否则只是一次性 finding）；
   - **有坏 fixture**：一份故意写坏的 `gate.json` 能让新规则亮红（否则是空规则）；
   - **不误伤**：上一轮**正确**的产物在新规则下仍然全绿（否则规则过严）。
5. **回归**：把"上一轮产物"作为回归样例入库（`tests/fixtures/gate_*.json`），
   新规则上线前必须证明：坏产物 → 红，好产物 → 绿。

## 4. 每条新规则的验收模板

```
规则 id：M51
触发信号：phase_entry_gap（来自 out/mine.json）
跨现场证据：v8.1 fix（evict 18 格全是 reset）、v8.1 stock（evict 格执行了真 evict）
坏 fixture：tests/fixtures/gate_evict_no_evict.json → assert_complete 抛 "declared entry"
好 fixture：tests/fixtures/gate_evict_ok.json → 全绿
误伤检查：v7.2 的 44 个 audit 单测 + 166 现场好产物仍绿
接线：PhaseGate.mark(entry=...), PhaseGate.required_entries, entries.track()
```

## 5. 反模式（会制造假收敛）

- 把一次性 finding 直接写成规则（未跨现场验证）→ 规则膨胀、互相打架。
- 规则只在"答案已泄露"的现场成立 → 下次换代码就失效。
- 规则只加严不配反证 fixture → 无法证明它真的会亮红。
- 用"更努力地看"替代结构化信号 → 回到 v1 的状态。
- 把 WEAK 当 INFO 直接忽略 → v8.1 fix 现场正是这样把 18 个 evict 格当成绿的。
  v8.3 已取消"不阻塞"等级：任何信号都让 `mine` 退出码为 1。

## 6. 历史回扫结论（v1→v8.1）

| 轮次 | 当轮漏掉的类别 | 当时靠什么补上 | 本协议下会被哪个信号提前点名 |
|---|---|---|---|
| v1 | 几乎无有效判决 | v2 六机制 | （无机读产物） |
| v2 | 1 伪 REFUTED、4 类漏 | v3 14 机制 | `na_only_phase`（若留产物） |
| v3 | 1 假阳性、几何/环境缺口 | v4 25 机制 | `unclosed_gate` |
| v4 | **2 条假 BLOCKER** | v5 外部复审 | 控制组缺失（REPORT 侧核对） |
| v5 | E2/E3/E4 全漏 | v6 五表 | `single_case_axis` + `latent_axis_silent` |
| v6 | E2/E3/E4 仍漏（自洽式守恒 117==117） | v7 七表 + 独立源 | `allocator_counter_drift`（若接 CV14） |
| v7.2 | 仓内自洽通过，但 D2/F4 不在考卷 | v8 覆盖门 | `allocator_missing_vertex`（负顶点） |
| v8 | 门被手写绕过 / 见证无断言 | v8.1 断言见证 | `entryless_cells` |
| v8.1 | evict 相位只跑了 reset；机制不可达即丢弃 | **v8.2：M51/M52/LATENT** | `phase_entry_gap` + `stamped_witness` + `latent_axis_silent` |
| v8.2 | 「声明与否」仍可自选；WEAK 可带进下一轮 | **v8.3：全部强制** | `phase_entries_undeclared` + `allocator_undeclared`（且任一信号退出码 1） |
| v8.3 | 只审「本轮跑过的用例」是否诚实；不看没跑的场景 / 只测一侧的上限 / 上一轮说「已修」 | **v8.4：跨轮回答** | `scenario_uncovered` / `scenario_single_case` / `threshold_side_missing` / `claim_unverified` |
| v8.4 | 注册场景是**本轮自己带的清单**；清单瘦则 F1/F2/F4 整体不被问；门过的表没进 `gate.json` 无法复矿 | **v8.5：第二注册表 + 产物可复矿** | `risk_unanswered` / `risk_axis_silent` / `risk_all_na` / `table_unserialized` |
| v8.5 | ① 注册表**问句措辞**引导错误实验：R-F2 只写 `cp`，现场只测 cp=1/2/4（ratio 恒 1）判 REFUTED，换 ratio=4 一测即红（真缺陷是漏乘 `compress_ratio`）⇒ 问句本身是考卷；② `ScenarioLedger.na()` 只要求非空理由，v8.4 已 EXEC 的 r5/r7/r11 在 v8.5 被**站不住的理由** NA 掉（场景轴退化） | **v8.5.1：注册表问句点名必测乘子** + **v8.6 候选：跨轮 NA 需证据**（上轮 EXEC 过的场景本轮 NA 必附「为何本轮不可达 + 尝试过什么」；`mine` 对"NA 理由点名了上轮用到的 API"报 BLOCKER + 场景账本 `--prior` 对照） | `risk_axis_silent`（措辞层由人审兜）+ 待定 `na_overturn_unevidenced` |

完整证据与逐轮产物路径见项目内 `mock_910b/docs/50-85_gate_self_iteration.md`。
