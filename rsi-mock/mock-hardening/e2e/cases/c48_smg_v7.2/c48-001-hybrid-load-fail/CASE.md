# c48-001-hybrid-load-fail

| 字段 | 值 |
|---|---|
| target | c48_smg_v7.2 |
| finding | C48-001 |
| level | L3 |
| entry | http:/v1/completions |
| fingerprint | img=sha256:6993d693d040…11846;vllm=0.23.0+empty;asc=0.23.0;torch=2.10.0+cpu;model=GLM-5.2(control)/DSV4-6group(trigger);groups=1/6;tp=1;pp=1;cpu-only;network=none |

## 进入条件（谓词）

1. `len(request.block_ids_by_group) > 1`（混合 KV 组；GLM-5.2 实测 1 组，**该分支对生产模型不可达**）。
2. 请求要 load 的某个组在 AscendStore 叶子 `get` 失败（元数据命中、数据面失败）。
3. 失败块 ∈ `record_failed_blocks`（本例 group1 / block 3465）。

## 控制组

- **行为对照（GLM 1 组）**：同一叶子失败 3/3 → `record_failed_blocks=[5,6,7]` → `_invalid_block_ids=[5,6,7]`
  → scheduler `Recovered from KV load failure: 1 request(s) rescheduled (384 tokens affected)`。
- **内容对照（DSV4，fail=off）**：同槽 get 成功 → `ret=0, wrote=true`，哨兵 0x5B 落盘，`pre 0x00 → post 0x5B`。

## 观测点

| 观测点 | 期望症状 | 实测读数 |
|---|---|---|
| 日志 | 多组分支打印 Skip invalid-block | `pool_worker.py:853 ERROR ... Skip invalid-block fallback ... failed_blocks={3465}` |
| `_invalid_block_ids` | 多组为空、单组非空 | 多组 `[]`；单组 `[5,6,7]` |
| 重算 | 多组无重算 | 无 `Recovered from KV load failure`；单组有（384 tokens） |
| HTTP | 请求继续 | 两组均 HTTP 200（probe 5001 tok，~2s） |
| KV 槽位内容 | 失败组未装载 | block 3465 group1：`ret=-1, wrote=false, sentinel_present=false, pre==post 全 0x00`（读 655360 B） |
| 内容正对照 | 成功装载 | 同槽 `ret=0, wrote=true, sentinel_present=true, changed=true` |

## 结论

- verdict: **CONFIRMED（L3）**
- impact: 多组模型上 AscendStore 某一家族的加载失败被静默丢弃（失败块从不回给 scheduler），
  请求继续执行，该家族 KV 槽位保持未初始化/旧数据；客户端无任何错误可见。
- 局限：
  - 模型替换：GLM-5.2（1 组，分支不可达）→ DSV4（6 组，同镜像同代码路径）；
  - 配置/叶子注入：`discard_partial_chunks=false`（seed 需要）、`force_exist` 假命中、
    `MOCK_C48_STORE_FAIL_GROUPS`（只在 probe 请求生效）、TP=PP=1；
  - 哨兵是叶子写入标记，证明"槽位是否被装载"；"attention 实际读到该槽位"由
    "不重算 + 槽位未写"推得，未做 decode 层读出量化。

## 复跑

```bash
# 166/199 侧：在 C48 镜像内（CPU-only, --network none）按 scripts/run_e2e.sh 执行
bash scripts/run_e2e.sh --case dsv4_multi   # 触发
bash scripts/run_e2e.sh --case glm_control  # 行为对照
bash scripts/run_e2e.sh --case dsv4_control # 内容对照
```

证据摘要：`evidence/{trigger,control}_{verdict,sentinel}.json`、`evidence/glm_control_verdict.txt`。
