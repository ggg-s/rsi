# 910B Mock 运行时

在没有华为昇腾 910B 卡的机器上，让 **vllm + vllm-ascend 的真实推理代码**跑起来。

本仓只包含 mock 运行时本体：**硬件替身 + 装配 + 假模型数据 + 启动脚本**。
不包含加严校验、故障注入、覆盖采集等验证能力（那些是内部工具，与上游版本强绑定）。

---

## 一、它做什么

把「伸向 910B 的那只手」换成 CPU 侧等价实现：

| 真实硬件 | 本仓的替身 |
|---|---|
| NPU 算子调用（`torch_npu`、`torch.ops._C_ascend.*`） | `mock_torch_npu`：stub + 私有 use1 后端 + 张量工厂补丁 |
| ACL 运行时（`libascendcl` / `libacl_rt` / `libascend_hal`） | `mock_acl` + `fake_libacl_rt` / `fake_libascendcl` / `fake_libascend_hal` |
| 算子库（`libopapi`） | `fake_libopapi` |
| HCCL 集合通信 | `mock_hcom` |
| HBM 显存分配 | 逻辑记账（水位可配），默认不真占物理内存 |
| Mooncake IPC 数据面 | `mock_mooncake`（unix socket 控制面 + shm 数据面） |
| `npu-smi` 等设备查询命令 | `mock_bin/npu-smi` |
| Ascend 直传面（`adxl` / `llm_datadist`） | `fake_cann_toolkit` |

**关键约束：调用次数、张量 shape、dtype、调用顺序完全不变。** vllm 的调度、KV cache 管理、P/D 分离、offload 决策等业务代码原样真跑，一行未改。

---

## 二、前置条件（务必先确认，否则跑不起来）

### 1. vllm-ascend 版本必须匹配 ⚠️ 最重要

拦截点绑在**具体函数名与调用链**上。已验证可用的组合：

| 组件 | 版本 |
|---|---|
| vllm-ascend | **0.23**（`6c3340db`） |
| vllm | `6bec981f` |
| mooncake | `2ccf4cb6`（#4001） |

**版本不匹配的后果不是跑不起来，而是跑起来了但拦截静默失效** —— 输出的全是假绿灯，比跑不起来危险得多。（历史教训：v0.23 → v0.30 升级时，按函数名建立的拦截清单被上游重构绕过两次。）

换版本 / 换模型的执行清单在高级仓：`mock-hardening/docs/02_PLAYBOOKS.md` §B（换版本）/ §C（新模型）；
更细的长文见同仓 `docs/reference/50-28`（版本适配样本）、`50-77`（执行清单）。

### 2. 需要真模型目录

`scripts/gen_fake_weights.py --real <真模型目录>` 从真权重的 `.safetensors` header 只读 shape（不读数据体），生成结构全真、数值随机的假权重。

**没有真模型权重就无法生成假权重，mock 连模型都加载不起来。** 本仓的 `fake_model/` 只含 config + tokenizer + quant 描述（22MB），不含权重。

### 3. 平台

- **ARM64**（本 mock 只做 arm64）
- **Python 3.12**
- 不需要 CANN、不需要 `/dev/davinci*`、不需要 NPU 驱动

### 4. 自备上游源码

本仓不含 `vllm_src/` / `vllm_ascend_src/` / `mooncake_src/`（`.gitignore` 已排除）。按上表版本自行 clone，放仓根同级的同名目录。

### 5. 先编 12 个假 .so（仓库里只有源码）

`mock_packages/` 下的假硬件库**不入库**（`.gitignore` 排除 `*.so`）。每个目录自带 `build.sh`，仓根执行：

```bash
for d in fake_libacl_rt fake_libascendcl fake_libascend_hal fake_libopapi \
         fake_libtorch_npu mock_hcom/fake_libhccl vllm_ascend_C_meta \
         fake_cann_toolkit; do
    ( cd "mock_packages/$d" && bash build.sh ) || echo "FAILED: $d"
done
```

产物清单（共 12 个）：`fake_lib*/{libascendcl,libacl_rt,libascend_hal,libopapi,libopapi_transformer,libcust_opapi,libtorch_npu}.so`、
`mock_hcom/fake_libhccl/libhccl.so`、`vllm_ascend_C_meta/libvllm_ascend_C.so`、
`fake_cann_toolkit/build/{libascendcl,libllm_datadist,libmetadef}.so`（仅 Ascend 直传面需要）。

**漏编的后果是启动时 `_C_ascend` 缺 op**（例如 `npu_hc_pre_v2`）—— 表现为
`Engine core initialization failed`，日志里能看到「C(host) 未加载，回落 C1」的告警。
构建需要 `g++`（arm64），不需要 CANN 头文件。

---

## 三、目录结构

```
mock-runtime/
├── mock_packages/          # 硬件替身（18 个包）
│   ├── mock_torch_npu/     #   核心：NPU 算子 stub + 私有 use1 后端（33 个 py）
│   ├── mock_acl/           #   ACL 运行时接口
│   ├── mock_hcom/          #   HCCL 集合通信
│   ├── mock_mooncake/      #   Mooncake IPC（含校验扩展点）
│   ├── mock_fla_npu/       #   fla_npu 算子包
│   ├── mock_memfabric/     #   memfabric_hybrid
│   ├── mock_vllm_ascend_ext/
│   ├── mock_bootstrap/     #   装配入口：install() 按序装各层
│   ├── mock_inject/        #   旁路适配（bypass：启动必需，非故障注入）
│   ├── mock_backends/      #   扩展契约：八类硬件能力 + 提供者自检
│   ├── mock_hooks.py       #   具名槽位：加严层唯一允许的挂接方式（4 个槽位）
│   ├── fake_lib*/          #   假 .so（libascendcl / libacl_rt / libopapi / libtorch_npu / libascend_hal）
│   ├── fake_cann_toolkit/  #   Ascend 直传面假库
│   ├── bench/              #   压测客户端
│   └── sitecustomize.py    #   PYTHONPATH 注入入口（MOCK_AUTOLOAD=1 生效）
├── scripts/
│   ├── start_common.sh     #   公共环境（MOCK_ROOT 自推导，可 env 覆盖）
│   ├── start_prefiller.sh  #   P 实例
│   ├── start_decoder.sh    #   D 实例
│   ├── start_unified.sh    #   PD 合一（不传 --kv-transfer-config）
│   ├── start_proxy.sh      #   负载均衡 proxy
│   ├── start_multi_pd.sh   #   多 P / 多 D 拓扑
│   ├── gen_fake_weights.py #   假权重生成
│   ├── ksm_up.sh           #   KSM 合并提示（大块内存可选）
│   ├── pp_int_probe.py     #   PP 中间量探针（sitecustomize 引用）
│   └── deploy_mock_container.sh
├── fake_model/             # 假模型 config + tokenizer + quant 描述（22MB）
├── mock_bin/npu-smi        # 假 npu-smi
├── EXTENDING.md            # 扩展指南：换硬件后端 / 新增能力契约
└── mock_packages/tests/    # mock 运行时自测（10 个测试模块 + 4 个辅助，139 用例）
```

扩展 mock 到别的硬件后端（950 / NVIDIA / 平头哥）见 `EXTENDING.md`；能力自检：

```bash
PYTHONPATH=mock_packages python3 -m mock_backends.verify   # 退出码 0 = 八类能力齐全
```

---

## 四、快速开始

```bash
# 1) 准备上游源码（放仓根同级目录）
git clone <vllm 仓库> vllm_src && (cd vllm_src && git checkout 6bec981f)
git clone <vllm-ascend 仓库> vllm_ascend_src && (cd vllm_ascend_src && git checkout 6c3340db)

# 2) 装依赖
pip install --break-system-packages torch safetensors

# 3) 生成假权重（需要真模型目录）
python3 scripts/gen_fake_weights.py \
  --real /path/to/real/model \
  --out  "$PWD/fake_weights/dsv4-w8a8" \
  --mode sparse        # sparse = 文件打洞，磁盘只占 KB 级

# 4) 跑自测（确认 mock 本体健康，不启动服务）
PYTHONPATH=mock_packages python3 -m pytest mock_packages/tests/ -q

# 5) 起 PD 合一实例
MOCK_AUTOLOAD=1 bash scripts/start_unified.sh
# 然后向 http://<ip>:19210/v1/completions 发请求
```

**P/D 分离**用 `start_prefiller.sh` + `start_decoder.sh` + `start_proxy.sh`，
三个脚本都会 `source start_common.sh` 拿到统一环境。

### 关键环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `MOCK_AUTOLOAD` | `0` | `1` 时 sitecustomize 自动装 mock（vllm CLI 新进程必需） |
| `MOCK_ROOT` | 脚本上级目录 | 仓根路径；容器内 bind mount 时可覆盖为 `/mock_910b` |
| `MODEL_PATH` | `${MOCK_ROOT}/fake_weights/dsv4-w8a8` | 假权重目录 |
| `MOCK_NPU_MEM_GB` | `64` | 逻辑显存水位（不真占物理内存） |
| `MOCK_HARDENING` | `0` | **本仓不含加严包，保持 0**。设为 1 时只多装 `mock_inject.faults`；随后尝试 `from hardening import attach, install`（需把高级仓放进 `PYTHONPATH`，缺包静默跳过） |
| `MOCK_REAL_ALLOC` | `0` | `1` 时真分配物理内存（OOM 测试用） |

端口默认：P `19200` / D `19201` / proxy `19202` / 合一 `19210` / KV `14001`&`13000`（都取高位避生产冲突）。

---

## 五、自测基线

本仓自带 10 个测试模块（另 4 个辅助文件），不依赖真实上游源码：

```bash
PYTHONPATH=mock_packages python3 -m pytest mock_packages/tests/ -q
# 期望：139 passed, 5 skipped
```

覆盖：私有 use1 后端、KV lazy 工厂、大算子守卫、权重名/shape 契约、graph capture、store 记账、std op 守卫。

**这些跑通只说明 mock 本体健康，不代表能起服务** —— 起服务还需要真权重与上游源码。

---

## 六、边界（不做什么）

- **不做算子精度**：算子返回值数值不要求与真机一致
- **不做性能模拟**：不要求与真机同速
- **不模拟 NPU 物理硬件**：定位是 qemu 角色，不是 910B 模拟器
- **不含加严校验器**：`hardening`（CV1~CV9）、注入、覆盖采集、风险闭环都在高级仓 `mock-hardening`（可选）
- **只做 vllm 层**：host 层不 mock

---

## 七、已知限制

| 现象 | 原因 |
|---|---|
| 起服务时报 `No module named 'vllm'` | 上游源码未就位或 `PYTHONPATH` 未含 `vllm_src` |
| 加载模型失败，提示权重文件不存在 | 未跑 `gen_fake_weights.py`，或 `MODEL_PATH` 指错 |
| 能起服务但行为与预期不符 | **优先怀疑版本不匹配导致拦截静默失效**，核对第二节版本表 |

---

## 八、许可与来源

内部工程产物，不含上游代码。上游组件（vllm / vllm-ascend / mooncake）遵循各自许可证，需自行获取。
