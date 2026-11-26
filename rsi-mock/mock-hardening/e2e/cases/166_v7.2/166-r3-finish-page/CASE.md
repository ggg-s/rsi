# 166-r3-finish-page

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R3（收尾步骤填满的压缩页不被持久化） |
| level | L2（行为级：offload 账本 / 存储页数；HTTP 仍 200） |
| entry | http:/v1/completions |
| fingerprint | img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;deploy=TP1;eager;6-groups;offload=2GiB |

## 进入条件（谓词）

1. G0 组（`ratio=4, eff=128`）的 offload 开启。
2. 请求总长度恰落在 G0 页边界上，且**最后一步就是收尾步**：本用例 prompt=380 + `max_tokens=4`，总长 384 = 3×128。
3. 收尾步的 prepare 只看到前 2 页已满（`hashable=2, new_store=2`），第 3 页在该步才填满但没有后续 prepare 再扫描它。

## 控制组

- 做法：**同一页在收尾前就已填满**——prompt=384（一次预填充把第 3 页填满，`max_tokens=3`）。
- 期望：正对照应 `hashable=3, new_store=3`，`store_complete n_blocks=3`；触发组只有 2/3。
- 辅助对照：prompt=380 + `max_tokens=5`（总长 385）仍只有 2/3，说明"仅仅把 max_tokens 加长"不能恢复——页在游标越过后不再回扫。

## 观测点

| 观测点 | 期望症状 | 实测读数 |
|---|---|---|
| 触发组 `cmpl-bf630c05040cf27a`（380+4=384） | 少 1 页 | `confirmed=379, G0 n_ids=3, scanned=3, not_hashable=1, hashable=2, new_store=2` |
| 触发组 `store_complete` | 2 页 | `idx=1, n_blocks=2` |
| 正对照 `cmpl-a06be73289eed1b9`（384+3） | 3 页 | `confirmed=383, G0 n_ids=3, scanned=3, not_hashable=0, hashable=3, new_store=3`；`store_complete idx=0, n_blocks=3` |
| 辅助对照 `cmpl-b5af558799cdff97`（380+5=385） | 仍 2 页 | `confirmed=379, hashable=2, new_store=2`；`store_complete n_blocks=2` |
| HTTP | 正常返回 | 三组均 200，completion 分别为 4 / 3 / 5 |

## 结论

- verdict: CONFIRMED
- impact: 每个"恰在页边界收尾"的序列都会漏掉最后一页的 CPU offload；对大量短请求/边界长度请求，CPU 池的命中前缀被系统性截短，`External prefix cache hit rate` 下降。请求正确性不受影响。
- 局限：L2（账本/存储页数）。正对照（预填充填满）与辅助对照（仅加长 max_tokens）把"收尾 vs 非收尾"隔离出来；未构造内容级证据，因为该缺陷的定义性后果就是页缺失。

## 复跑

```bash
E2E_ROOT=$PWD/e2e/cases/166_v7.2/harness \
  bash e2e/cases/166_v7.2/166-r3-finish-page/run.sh
```
