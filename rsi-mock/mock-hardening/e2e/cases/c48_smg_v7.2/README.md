# C48-SMG v7.2 E2E cases

目标环境：C48-SMG 镜像（`sha256:6993d693d040…`），vllm `0.23.0+empty` / vllm-ascend
`0.23.0`，torch `2.10.0+cpu`，CPU-only mock（`--network none`）。模型按各用例的
`cases/*.env` 选择（GLM-5.2 / DSV4 形态）。所有用例只读挂载源码与模型，不改被测源码。

入口固定在宿主机 `199`（`ssh -p 19922 root@127.0.0.1`），工作区 `/root/c48_e2e_w4`
（可用 `REMOTE_WS` 覆盖）。挂载依赖：`/home/mock_910b`（mock 运行时）与 mock-hardening
（加严资产）。

| 用例 | 发现 | 等级 | 判定 | 复跑 |
|---|---|---|---|---|
| `c48-001-hybrid-load-fail` | C48-001 混合组 KV 加载失败后静默、不回退重算 | L3 | CONFIRMED | `bash e2e/cases/c48_smg_v7.2/c48-001-hybrid-load-fail/scripts/run_e2e.sh --case dsv4_multi` |
| `c48-002-guard` | C48-002 守卫可达性（纯算术复现，不加载 vllm） | L4 | UNREACHABLE（`G%H!=0` 几何在构造期 assert） | `python3 e2e/cases/c48_smg_v7.2/c48-002-guard/test_guard.py` |
| `c48-003-offload-flush` | C48-003 SimpleCPUOffload 的 preempt flush 不等在飞 D2H | L2 | CONFIRMED（内容 L3 待逐块哨兵） | `bash e2e/cases/c48_smg_v7.2/c48-003-offload-flush/run.sh trigger`（对照 `control`） |

每个用例目录含：`CASE.md`（进入条件、控制组、实测读数、边界）、`cases/*.env`（配置）、
`patches/`（只读探针钩子）、`scripts/`（宿主与容器内执行脚本）、`evidence/`（原始
日志/JSONL/判据输出）。

## 注意事项

- `c48-003` 的 `run.sh trigger` 使用 `R57_HOLD_UNTIL_FLUSH=1` 构造“慢 D2H”；`control`
  跑同负载但拷贝即时完成。两者只差“flush 时是否仍有在飞拷贝”一个变量。
- `c48-003` 的内容级（L3）判据**尚未成立**：mock 的 KV 内容均匀，src/dst digest 是同一
  常量，不能区分“未污染”和“被污染后写回相同常量”。要升 L3，需在 KV 写叶子写逐块唯一
  哨兵，再按标记比例校验（见 CASE.md“下一步”）。
- 停容器用 TERM；不要 `kill -9`，否则 `/dev/shm` 会残留段并影响下一轮。
