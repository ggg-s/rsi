# 166-r1-prefix-hit

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R1（`update_state_after_alloc` 用裸 block_size 推导压缩组虚块，命中时越界） |
| level | L1（请求级：EngineCore traceback + HTTP 500） |
| entry | http:/v1/completions |
| fingerprint | img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;deploy=TP1;eager;6-groups;config_substitute=E2E_FORCE_HIT |

## 进入条件（谓词）

1. **必要条件**：`get_num_new_matched_tokens()` 返回 `num_external_tokens > 0`，且该组 `compress_ratio > 1`（本基线 G0 ratio=4、G1 ratio=128）。
2. 消费端 `update_state_after_alloc`（stock）用 `g_block_size = spec.block_size * cp_world_size` 计算 `n_computed_g`/`gpu_ext_start`，漏乘 `compress_ratio`，于是 `group_gpu_ids[gpu_ext_start + i]` 越界。
3. **生产几何下该必要条件不可达**（两条独立硬闸门，见 §"生产配置的不可触发证明"）。
4. **缩减/注入几何**：`config_substitute=E2E_FORCE_HIT=4096` 只替代生产者（对已有 GPU 前缀且真实 hit=0 的请求注入 `num_external_tokens=4096` 并按每组真实页提供块），消费端保持 stock。

## 控制组

- 做法：同一注入、同一请求（A=4096、B=9216），只把消费端换成 ratio-aware 副本（`E2E_CONSUMER_RATIOAWARE=1`：仅两处 `g_block_size` 乘 `compress_ratio`，其余 stock）。
- 期望：stock 在 B 上 EngineCore 致命 + B=500；控制组 B=200 且 `usa num_ext=4096` 正常返回，无 `usa_error`。

## 观测点

| 观测点 | 期望症状 | 实测读数 |
|---|---|---|
| stock A 请求 | 正常 | `gnmt hit=0`、`usa num_ext=0`、200 |
| stock B 请求（注入 4096） | 越界 | `force_hit hit=4096, n_groups=6`；`usa_error`（`groups=[64,2,256,256,4096,1024]`）；EngineCore `manager.py:388 IndexError: list index out of range` |
| stock B HTTP | 500 | `POST /v1/completions HTTP/1.1" 500 Internal Server Error`，随后 `EngineDeadError` |
| 控制组 B 请求 | 正常 | `usa num_ext=4096, groups=[64,2,256,256,4096,1024]`，无异常；`POST ... 200 OK`（completion=4, prompt_tokens=9216） |
| 控制组消费者安装 | 2 处替换 | `consumer_ratioaware_installed replacements=2`（3 个进程各一份） |
| 生产几何（无注入） | CPU hit 恒 0 | `r1/r1x`：`gnmt n_computed=4096/8192, hit=0`；`flch(tag=cpu) max_hit=4095/1023/8191, hit_len=0` |

## 结论

- verdict: CONFIRMED（`config_substitute=E2E_FORCE_HIT=4096`；消费端 stock）
- impact: 一旦 offload 生产者给出正的 CPU 前缀命中（例如缩减为单压缩组几何、或组页/哈希粒度对齐后的真实命中），调度器在 `update_state_after_alloc` 直接越界，EngineCore 致命，该引擎后续所有请求 500（本用例 B=500）。这是可用性级后果，不是账本偏差。
- 局限：生产 6 组几何下该分支**不可达**（见下节）。注入只替代生产者返回值，消费端是 stock；控制组用同一注入证明"差别只在 ratio 是否乘进去"。

### 生产配置的不可触发证明（谓词互斥）

生产几何（G0 [32,4,128]、G1 [32,128,4096]、G2/G3 [32,1,32]、G4 [2,1,2]、G5 [8,1,8]）下：

1. **G1 大页闸门**：同前缀请求的 GPU 命中恒为 `floor((N-1)/4096)*4096`（N=8192→4096，N=9216→8192），吃光所有完整 G1 页；offload 只查询其后的剩余 `(N-1) mod 4096 < 4096`。G1 的 `max_num_blocks = max_hit_len // 4096 = 0` ⇒ `HybridKVCacheCoordinator` 取组最小值 ⇒ `hit=0`（实测逐组 blocks 全 0、`hit_len=0`）。
2. **SWA/state 尾部闸门**：一次全预填充后 G2–G5 真实落盘仅 8/8/8/32 块（远少于 token 定律），CPU 池只有窗口尾部；任何更早偏移的查询对它们都是 0 命中，混合 min 仍为 0。该闸门与 GPU 淘汰策略无关。

两条闸门互相独立，任一都使 `num_external_tokens=0`，`update_state_after_alloc` 在 `num_external_tokens == 0` 处提前返回。故**生产配置不可达**；缺陷本身已由缩减/注入几何在 stock 消费端上证实。

## 复跑

```bash
# 生产配置（期望 hit=0 / HTTP 200；对应 prod_unreachable_probe.jsonl）
E2E_ROOT=$PWD/e2e/cases/166_v7.2/harness \
  bash e2e/cases/166_v7.2/166-r1-prefix-hit/run.sh prod

# 缩减/注入几何（stock 期望 500 + IndexError；control 期望 200）
E2E_ROOT=$PWD/e2e/cases/166_v7.2/harness \
  bash e2e/cases/166_v7.2/166-r1-prefix-hit/run.sh injected
```
