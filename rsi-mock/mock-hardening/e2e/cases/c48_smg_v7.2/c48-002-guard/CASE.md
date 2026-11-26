# c48-002-guard

| 字段 | 值 |
|---|---|
| target | c48_smg_v7.2 |
| finding | C48-002 |
| level | L4（可执行分析；manifest 落 L2，因 `e2e/lint.py` 的 LEVELS={L1,L2,L3}） |
| entry | analysis:config_data.py |
| fingerprint | img=sha256:6993d693d040;vllm=0.23.0+empty;asc=0.23.0;torch=2.10.0+cpu;model=GLM-5.2/DSV4-6g;tp=1;pp=1 |

锚点（C48 镜像源码，`md5=571f684b7ab8cad957619fa1ad231075`，本机副本与 199 `/root/c48_src` 一致）：

- `config_data.py:1010` `full_block_count = target_token_len // cache_transfer_granularity`
- `config_data.py:1011-1015` `boundary_without_hash = target>0 and target%G==0 and full_block_count > len(block_hashes)`
- `config_data.py:1016-1017` 回退 `num_tokens_to_save = len(block_hashes) * cache_transfer_granularity`
- `pool_scheduler.py:112-119` `H=(hash_block_size or min(original))*cp_scale`；`assert grouped_block_size[g] % H == 0`（逐组）
- `pool_scheduler.py:403-406` `_get_group_block_size` 返回 grouped（已含 cp_scale）
- `pool_scheduler.py:417-425` `G = lcm(lcm_block_size, *(grouped_block_size[g] * family_ratio(g)))`
- `config_data.py:134-142` `family_ratio(cN)=N`；`get_cache_family_granularity(b,f)=b*N`

## 进入条件（谓词）

1. G 与 H 由同一 scheduler 构造：`H | grouped_block_size[g]` 对每个组成立（源码 assert）。
2. 到达守卫的输入满足 `N>0 ∧ N % G == 0`（G 对齐边界）。
3. `block_hashes` 为按 H 粒度给出的满块哈希，vLLM 至多缺**最后一个**满 H 块（producer lag ≤ 1）。

## 控制组

- **全哈希对照**：同上输入但 `len(block_hashes)=N//H`（无缺块）→ 守卫必为 False，且账本 == N。
- **SYNTHETIC 反例（区分度证明）**：人为构造 `G % H != 0`（如 G=100,H=128,N=200）→ 守卫在“全部可用哈希都在”时也会 True；再构造 `G%H!=0` 且 G<H（G=3,H=2,N=6）→ True。这两档**被源码 assert 排除**，仅用于证明测试本身不空转。
- **SYNTHETIC 生产者违约**：`len(block_hashes)=0`（N=8192,G=1024）→ True。说明守卫只在哈希表为空/被截断时才可能触发。

## 观测点

| 观测点 | 期望症状（若守卫可触发） | 实测读数（`test_guard.py`） |
|---|---|---|
| GLM c1+c8（G=1024,H=128,r=8） | 某 G 对齐 N 上守卫 True | N=8192, len=63：`8 > 63` = **False**（全部网格 False） |
| DSV4 6 组（G=4096,H=2,r=2048） | 某 G 对齐 N 上守卫 True | N=8192, len=4095：`2 > 4095` = **False**（全部网格 False） |
| cp_scale=2（G=2048,H=256,r=8） | 同左 | 全部网格 **False** |
| 单组 c1（G=H=128,r=1） | 守卫可 True | N=256,len=1：True，但 `wrong=correct=128`（量纲正确，无害） |
| 审计点 N=8192,len=63 | 若守卫死，账本应停在 N，而真实可存 7168 | `ledger_actual=8192` vs `storable=7168`，over-count=1024 |
| SYNTHETIC G%H!=0（G=100,H=128,N=200） | 守卫 True | True（**SYNTHETIC**，非法几何） |
| SYNTHETIC 空哈希（N=8192,G=1024,len=0） | 守卫 True | True（**SYNTHETIC**，生产者违约） |

## 结论

- verdict: UNREACHABLE
- 不可触发证明（类型：**谓词互斥 + 输入不可产出**）：
  1. **H | G 是源码不变量**：`pool_scheduler.py:116-119` 断言每个 grouped_block_size 都被 H 整除；G 是 `lcm(lcm_block_size, grouped_block_size[g]*ratio)`，每个求和项都是 H 的倍数，故 `G % H == 0` 恒成立。`G % H != 0` 的几何在构造期即触发 assert（路径不存在）。
  2. 于是 `N % G == 0 ⇒ N % H == 0`，且 `N//H = (N//G) * (G//H)`。令 `k=N//G`、`r=G//H`。
  3. producer 至多缺最后一个 H 块 ⇒ `len(block_hashes) ≥ N//H − 1 = k*r − 1`。
  4. 守卫 `full_block_count > len(block_hashes)` 即 `k > k*r − 1`。当 `r ≥ 2` 且 `k ≥ 1` 时 `(r−1)k ≥ 1` ⇒ `k ≤ k*r − 1` ⇒ 守卫 **恒 False**。
  5. `r == 1`（G==H，单组 c1 无压缩）是唯一能触发的合法几何，但此时回退 `len*G == len*H` 量纲正确，不构成 C48-002 的错缩放缺陷。
  6. 结论：**“错缩放回退被触发”不可达**。守卫恒假本身是真实后果（C48-001：N=8192,len=63 时账本 8192 vs 可存 7168，多记 1024），但那是“守卫不触发”导致，与“守卫触发”互斥——故本用例判 UNREACHABLE。
- impact: 守卫恒假使 G 对齐边界多记一个 G 块（1024 token）的已存账，属潜伏缺陷（由 C48-001 承接，不在本用例判据内）。
- 局限：
  - 结论依赖 producer lag ≤ 1；若 `block_hashes` 为空/被上游截断（`len < N//G`），守卫可达——已作为 SYNTHETIC 显式记录，但审计配置（prefix caching 开、哈希连续）下不产生该输入。
  - 纯算术复现（不加载 vllm）；几何族比例取自 166 `stage5_gate` 探针与 C48 GLM 配置，比例的具体取值不影响证明（只需 granularity 为 H 的整数倍，由源码 assert 保证）。
  - 本用例未在 C48/166 运行时复跑原 `c48_v72_001_boundary_guard.py`（避免与在用容器/服务争用），数值与 199 审计日志一致。

## 复跑

```bash
python3 e2e/cases/c48_smg_v7.2/c48-002-guard/test_guard.py
```

`test_guard.py` 为纯 Python（无 vllm 依赖），网格覆盖 GLM c1+c8 / GLM sparse-only / 166 DSV4 6 组与 5 组探针 / requested H=2 / cp_scale=2 / 单组 c1（G==H），并含 SYNTHETIC 反例；exit 0 = 全部不变量成立。
