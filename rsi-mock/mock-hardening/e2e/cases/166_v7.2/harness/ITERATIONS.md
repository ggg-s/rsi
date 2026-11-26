# E2E Iterations (166 baseline, CPU-only mock runtime)

| round | 目标 | 做了什么 | 结果 | 下一步 |
|---|---|---|---|---|
| 1 | 确认 166/镜像/源码可访问 | ProxyJump 199->166；读 image 内 vllm/torch/模型路径 | OK：vllm 0.25.1 clean source、torch 2.10.0+cpu、模型 294G 只读 | 试 mock 启动 |
| 2 | mock 能否挂 0.25.1 | `MOCK_AUTOLOAD=1` + `PYTHONPATH=mock_packages` 跑 `vllm serve` | FAIL：`vllm_version_is` 抛 `vllm.__version__=dev`；sitecustomize 报 torch_npu 已导入 | 修版本/torch_npu |
| 3 | 修版本与 torch_npu 预导入 | `VLLM_VERSION=0.25.1`；查得 `mock_bootstrap.ensure_build_generated_modules` 探测 `import vllm_ascend` 触发 torch_npu | 定位根因；写可写适配 `mock_patch/sitecustomize.py` 预置 `vllm_ascend._build_info` stub 后再 install | 重跑 |
| 4 | 适配站点自定义 | 重跑 | PASS mock install；新阻点 triton ascend driver `torch_npu.__file__` 缺失 | 设 `__file__` + fake lib |
| 5 | triton 后端 | 构建 fake_libtorch_npu.so（/work）；设 `TRITON_ASCEND_ARCH`/`LD_LIBRARY_PATH`；设 mock torch_npu `__file__` | PASS triton import | 全量 boot |
| 6 | C op 覆盖 | C1 只注册 45 op，缺 DSV4 `npu_hc_pre_v2` | 构建 C(host) 四件套 fake_libtorch_npu/fake_libascendcl/fake_libopapi/vllm_ascend_C_meta 到 /work | 重跑 |
| 7 | 首次全量 boot | C(host) 加载 50 op；权重加载 20s（mock fast load） | FAIL 于 profiling：`aclnnHcPre` 解析到 CANN 真库（需真 NPU） | 覆盖 opapi 解析 |
| 8 | opapi 解析 | `ASCEND_OPP_PATH`/`ASCEND_CUSTOM_OPP_PATH` 指向 /work fake vendor tree | 仍失败：子进程 env 被 vllm-ascend 覆盖为 `_cann_ops_custom/vendors/custom_transformer`（其 libcust_opapi 的 aclnnHcPre 需真 NPU） | 在 adapter 启动脚本里改写子进程 env |
| 9 | 子进程 env 改写 | adapter `_fix_opp_env()`：发现 `_cann_ops_custom` 就改指 fake_opp（在 C(host).so 加载前） | 子进程 env 已是 fake_opp；重启等 ready | 等待模型加载 + profiling 通过 |
| 10 | 探针 | 新增 `mock_patch/e2e_probe.py`（只读包装 gnmt/usa/_prepare_eager_store_specs/request_finished），输出 probe.jsonl | 同步到 166 | 用例中 E2E_PROBE=1 启用 |
| 11 | offload 连接器 | 起来后崩溃于 `cpu/spec.py:139 CPU Offloading ... only CUDA/XPU` | 发现漏了生产 env `VLLM_USE_SIMPLE_KV_OFFLOAD=1`（选 SimpleCPUOffloadConnector，非通用 CUDA-only 连接器） | 加 env |
| 12 | 首次 READY | vllm serve READY；`SimpleCPUOffloadNPUWorker`，22 个 NPU KV tensor，17876 CPU blocks；几何=**G0 r4/eff128、G1 r128/eff4096、G2/G3 r1/eff32、G4 eff2、G5 eff8** | ✅ 运行时可用 | 发首个请求 |
| 13 | 首请求 | prompt 1024 返回 500：worker `_compute_slot_mapping` `IndexError: index 8 out of bounds for axis 0 with size 8`（G1 r128：表列已除 ratio，核虚块仍按物理 32）| 这是 CLAUDE.md 记录的上游 stock 缺陷（与 R1/R2/R3 无关）；在探针里做 ratio-aware 虚块大小适配（仅影响地址推导） | 重启重试 |
| 14 | 重启 + 请求 | E2E_PROBE=1 重起，slot 适配生效 | ✅ 首请求 1024+1 → **HTTP 200**（15.5s）；几何确认 6 组：G0 AscendMLAAttentionSpec r4、G1 r128、G2/G3/G4/G5 AscendSlidingWindowMLASpec r1 | 跑 R2/R3 |
| 15 | R2 小用例 | server(2048,16G)：`r2_control` 128+4、`r2` 120+10 | ✅ **R2 CONFIRMED**：case G0 在 128 页未满时被扫描→cursor+1（late_skip=1），finish aligned128 期望 1 实际 new_store=0；control(128 一步预填) 期望 1 实际 1 | 跑 R3/R1 |
| 16 | R1 可达性 | A=512/4608 + fillers；观测 CPU 侧只有 G0 有 hash（其余组 block_hash=None）；192s 步长 ~13s/step | 首次 A=512+filler 后 B `gnmt hit=0`（GPU 仍有 4096 命中或 CPU 多组 min=0）；改为 A=4608（G1 页满+G2..G5 窗口块可缓存，store_complete=65）| 继续加大 filler 逼 GPU 全淘汰，再看 CPU hit |
| 17 | R1 证明探针 | `e2e_probe.py` 新增 `_patch_cpu_coordinator_hits`：包装 `HybridKVCacheCoordinator.find_longest_cache_hit`，对 CPU/GPU 池分别输出逐组 `blocks/hit`（`flch` 事件）；`inspect_probe.py` 打印 | 用于把“CPU hit=0”归因到具体组（混合组取 min）而非猜测 | 全量重跑取证据 |
| 18 | R3 对照修正 | 发现 R3 原对照（380+5）因 R2 游标叠加同样缺页，无法隔离“收尾 vs 非收尾”；新增 `r3_prefill`（prompt 384 一次预填充即填满页 2）作为正对照；保留 r3_control 作辅助 | 停掉本轮中途 harness（只动自己的 e2e_srv），同步后重启 | 全量重跑：r3 期望 2/3、r3_prefill 期望 3/3 |
| 19 | R1 加强构造 | R1 组 filler 2→3（3×8192 干扰，超 GPU KV≈15713 tokens），仍尝试逼 GPU 全淘汰后看 CPU hit | 与 §17 探针同批运行 | 读 `flch(cpu)` 逐组值定终判 |
| 20 | 最终全量 | `run_e2e.sh`：small 组 `r2_control r2 r3 r3_control r3_prefill`，r1 组 `r1_control r1`；每组结束把 `probe.jsonl` 快照为 `probe_group_<tag>.jsonl`；结束跑 `summarize.py` + `inspect_probe.py` 逐组摘要 | R2：对照 store 1/触发 0（late_skip=1）；R3：触发 2/3；R1：B `ncomp=4096,hit=0`，CPU 逐组 blocks 全 0，HTTP 200 | r3_prefill(mt=1) 无效（预填充步即结束、无 decode prepare）→ 改 mt=3 重跑；R1 加 r1_ext 更长 B |
| 21 | 补跑对照与加强构造 | (a) `r3_prefill` 改 mt=3 独立跑 `r3p` 组；(b) 新增 `r1_ext`（B=9216=A 前缀+1024 新 token，`MAX_MODEL_LEN=12288`）跑 `r1x` 组 | (a) r3_prefill **3/3**（store_complete n=3）→ R3 正对照成立；(b) B `ncomp=8192`（GPU 吃掉 2 个 G1 页）→ 剩余 1023<4096 → G1 仍 0、`hit=0`、HTTP 200 | 结论：R1 生产几何 **UNREACHABLE**——两条独立闸门（G1 4096 页 vs <4096 剩余；G2–G5 只存窗口尾部 8/8/8/32 块），混合 min 恒 0 |
| 22 | R1 第二轮·方案 A 评估 | 读 `deepseek_v4.py`：`DeepseekV4Attention` **无条件**建 `AscendDeepseekV4SWACache` + `Compressor`，config/`--hf-overrides` 无法去掉 SWA/state 组；换 architecture 则 mock 的 DSV4 op 覆盖不适用 | 改用 `E2E_FORCE_HIT` 注入生产者（消费端 stock），模拟“全组按 G0 ratio4/页128”的缩减几何 | 跑 stock 注入 |
| 23 | R1 第二轮·触发 L1 | `E2E_FORCE_HIT=2048`（A=B=8192；B 真实 ncomp=4096/hit=0），提供 16 个 G0 CPU 块 | **EngineCore 致命**：`manager.py:388 gpu_block_ids.append(group_gpu_ids[gpu_ext_start + i])` → `IndexError: list index out of range`；`EngineDeadError`；**B HTTP 500**，A 200 | R1 **CONFIRMED L1**（缩减/注入几何） |
| 24 | R1 第二轮·控制组三修 | (1) force=2048 → ratio-aware 在 G1（eff 4096）断言 `2048 not aligned to 4096`；(2) force=4096 + A=B=8192 → scheduler `assert num_new_tokens>0`（占满）；(3) A=4096、B=9216、`MAX_MODEL_LEN=12288`，但只给 G0 块 + 返回 `is_async=False` → 撞 `_update_from_kv_xfer_finished assert is_finished` | 见 `logs/group_r1r2c.log` / `group_r1r3.log` | 需按每组真实页给块 + 返回 `(hit, True)` |
| 25 | R1 第二轮·方案 B | `--no-enable-prefix-caching` + 生产几何，A/B=8192 | `simple_cpu_offload_connector.py:83`：`Detected prefix caching disabled, disabling CPU offload since it requires prefix caching.`；`External prefix cache hit rate: 0.0%`；探针 0 个 `gnmt/prep` 事件；A/B 200 | 方案 B 不可行（offload 与 prefix caching 强绑定），如实记录 |
| 26 | incident | `e2e_prod` 在 17:26-17:29 被主代理误删并重建（166）；我的 R1 实验跑在 **166 `e2e_srv`（port 18080）**，`r1force` 于 17:31 正常 EXIT=0 并取到 IndexError | 无实验被该重启打断 | `incident: e2e_prod removed/restored, affected_run=none`；未触碰 `flamboyant_brattain` |
| 27 | R1 第二轮·最终匹配对 | `E2E_FORCE_HIT=4096`、A=4096、B=9216、`MAX_MODEL_LEN=12288`；注入按每组真实页给块 `[32,1,128,128,2048,~305]` 并返回 `(4096, is_async=True)`；stock(r1s4) vs ratio-aware(r1c4) | **stock**：A 200、**B 500**、`manager.py:388 IndexError`；**control**：A 200、**B 200（completion=4, prompt_tokens=9216）**、`usa num_ext=4096` 无异常 | **R1 CONFIRMED L1**（`config_substitute=E2E_FORCE_HIT`），清洁判别 |
