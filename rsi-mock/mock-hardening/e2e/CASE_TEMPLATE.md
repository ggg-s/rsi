# 用例元数据模板（入库必填）

复制到 `cases/<target>/<case_id>/CASE.md` 并逐项填写。`lint.py` 会读取下表字段，缺项即拒绝入库。

```markdown
# <case_id>

| 字段 | 值 |
|---|---|
| target | <166_v7.2 / c48_smg_v7.2 / ...> |
| finding | <R1 / C48-001 / ...> |
| level | <L1 请求级 / L2 行为级 / L3 内容级> |
| entry | <http:/v1/completions / engine> |
| fingerprint | <img=...;vllm=...;asc=...;torch=...;deploy=...> |

## 进入条件（谓词）

1. <条件1，来源：配置/负载/时序/状态>
2. <条件2 ...>

## 控制组

- 做法：<关条件 / 等价实现 / 边界反证>
- 期望：<控制组读数；现象消失的具体表现>

## 观测点

| 观测点 | 期望症状 | 实测读数 |
|---|---|---|
| <http / log / ledger / hit_len / content> | <...> | <运行后填写> |

## 结论

- verdict: <CONFIRMED / NOT_TRIGGERED / UNREACHABLE / NA>
- impact: <触发后用户/账本可见的后果>
- 局限：<等级降级原因、偶发性、未控变量>

## 复跑

```bash
bash cases/<target>/<case_id>/run.sh
```
```

## lint 规则

- `target`、`finding`、`level`、`entry`、`fingerprint`、`进入条件`、`控制组`、`观测点`、`复跑` 缺一不可。
- `level=L1` 时 `entry` 必须是 `http:` 开头；`entry=engine` 只能配 `L2`/`L3`。
- `verdict=UNREACHABLE` 必须在 `## 结论` 里附"不可触发证明"三条之一（谓词互斥 / 输入不可产出 / 路径不存在）。
- `verdict=CONFIRMED` 必须有 `control` 且控制组读数与实验组不同。
