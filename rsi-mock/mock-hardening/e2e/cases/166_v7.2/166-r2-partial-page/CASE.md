# 166-r2-partial-page

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R2（压缩页首次扫描时未满 → 到界后不再回扫 → 该页永不落盘） |
| level | L2（行为级：offload 账本 / 存储页数；HTTP 仍 200） |
| entry | http:/v1/completions |
| fingerprint | img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;deploy=TP1;eager;6-groups;offload=2GiB |

## 进入条件（谓词）

1. 存在一个 `compress_ratio>1` 的 KV 组（本基线 G0：`block_size=32, ratio=4, eff=128`），且 offload 开启（`VLLM_USE_SIMPLE_KV_OFFLOAD=1` + `--kv-offloading-size>0`）。
2. 该组的一个逻辑页在**第一次被 store 扫描时尚未填满**（`n_ids>0`、`scanned>0`、`not_hashable=1`）。
3. 请求继续 decode，使该页在**后续步骤中填满**（本用例 prompt=120 + `max_tokens=10`，第 128 token 的边界在 decode 中跨过）。
4. 扫描游标随步骤前进，不再回扫已跳过的页（`late_hashable_skipped=1`）。

## 控制组

- 做法：同样 128-token 的 G0 页，但**一次预填充就填满**（prompt=128，`max_tokens=4`；首次扫描在 `confirmed=127` 时该页已满）。
- 期望：控制组在第一次扫描即 `hashable=1, new_store=1`，随后 `store_complete n_blocks=1`；触发组同一页无 `store_complete`。

## 观测点

| 观测点 | 期望症状 | 实测读数 |
|---|---|---|
| `prep` 首次扫描（触发组 `cmpl-9a897e045a4ea165`） | 页未满 → 不存 | `confirmed=119, G0 n_ids=1, scanned=1, not_hashable=1, hashable=0, new_store=0` |
| `prep` 到界后（触发组） | 跳过后不再回扫 | `confirmed=127, G0 n_ids=1, scanned=0, late_hashable_skipped=1, new_store=0` |
| `store_complete`（触发组） | 缺失 G0 页 | 该请求无任何 `store_complete` |
| `prep` 首次扫描（控制组 `cmpl-b10bdb8600110112`） | 页已满 → 存 | `confirmed=127, G0 n_ids=1, scanned=1, not_hashable=0, hashable=1, new_store=1` |
| `store_complete`（控制组） | 1 页 | `idx=0, n_blocks=1` |
| HTTP | 正常返回 | 触发组 200（completion=10）；控制组 200（completion=4） |

## 结论

- verdict: CONFIRMED
- impact: 该 G0 压缩页永远不会进入 CPU offload 池；后续同前缀请求在 CPU 侧无法命中这一页，`External prefix cache hit rate` 与 offload 复用率被系统性低估。请求正确性不受影响（HTTP 200、completion 数正确）。
- 局限：证据等级 L2（账本/存储页数），未把它降为内容级 L3——本用例不引入延迟或破坏 stock 语义，触发页缺失本身就是 R2 的定义性后果。等级判据与 FIDELITY 中"只读探针"一致；唯一的行为补丁是与 R2 无关的 slot-mapping 地址推导适配。

## 复跑

```bash
E2E_ROOT=$PWD/e2e/cases/166_v7.2/harness \
  bash e2e/cases/166_v7.2/166-r2-partial-page/run.sh
```
