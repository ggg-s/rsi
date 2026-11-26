# vllm_ascend_C_meta — 真 vllm-ascend C++ host 逻辑 + CPU 双 key（F19 / 方案 B）

## 一句话

把**真源码** `csrc/torch_binding.cpp`（shape/dtype 校验 + 输出分配）编译出来，
并把这些 op **额外注册到 CPU dispatch key** —— 使 mock（CPU 张量）能跑
**真 vllm 的 C++ host 代码**，而 NPU 计算走**假 opapi**。

## 与其它两条路线的本质差异

| | **本方案（B）** | A'：Python 重写 | 现状（F19 报错时） |
|---|---|---|---|
| 跑的是谁写的代码 | **vllm 真源码**（`torch_binding.cpp` 原样编） | 手抄的 Python 翻译 | — |
| `TORCH_CHECK` 校验 | ✅ 真跑 | ❌ 需手动重写 | ❌ op 不可访问 |
| `at::empty` 按 shape 分配 | ✅ 真跑 | ⚠️ 复刻 | ❌ |
| 硬件计算 | 假 opapi 空实现 | 无 | ❌ |
| vllm 升级后 | 自动跟进（重跑 build.sh） | 需人工跟进 | — |

## 三个组件（缺一不可）

```
mock_packages/
├── vllm_ascend_C_meta/     ← 本目录：真 host 逻辑 + CPU 双 key
│   ├── gen_dual_key_bridge.py   从真源码解析注册表 → 生成桥
│   ├── dual_key_bridge.cpp      （生成物，勿手改）
│   ├── build.sh
│   └── libvllm_ascend_C.so      （产物，1.7MB）
├── fake_libtorch_npu/       ← 11 个 c10_npu::/at_npu:: 符号（真库不能参与）
└── fake_libopapi/           ← 2502 个 aclnn* 空实现（硬件下沉走这里）
```

## 工作原理（容器内亲验，2026-09-20）

```
deepseek_v4.py:971  torch.ops._C_ascend.npu_hc_pre_v2(x, ...)      ← CPU 张量
   │
   ├─ dispatch 命中 **CPU key**（本 .so 补注册）
   ▼
npu_hc_pre_v2_npu(...)                    ← ★真源码 torch_binding.cpp:1577
   ├─ check_hc_pre_shape_and_dtype(...)   ← ★真 TORCH_CHECK 真跑
   ├─ construct_hc_pre_output_tensor(...) ← ★真 at::empty 按 x.shape 分配
   └─ EXEC_NPU_CMD(aclnnHcPre, ...)
        ├─ c10_npu::getCurrentNPUStream() → fake_libtorch_npu（哑 stream）
        ├─ dlopen libcust_opapi.so + dlsym aclnnHcPre → fake_libopapi（返回 0）
        └─ 输出张量内容未写（mock 不关心数值）
```

## 关键事实（容器实测，均为一手证据）

### 1. 编译零错误

```bash
g++ -std=c++17 -O1 -fPIC -shared -o libvllm_ascend_C.so \
    dual_key_bridge.cpp NPUBridge.cpp NPUStorageImpl.cpp \
    -I{torch,torch_npu,CANN}/include -D_GLIBCXX_USE_CXX11_ABI=1 \
    -ltorch -ltorch_cpu -lc10 -ltorch_python \
    -Wl,--unresolved-symbols=ignore-all
```

产物 1.75MB，NEEDED 仅 torch 系列 + libc（**不含** `libtorch_npu.so` / `libascendcl.so`）。

### 2. **不**链接真 `libtorch_npu.so`

原因（实测）：`LD_PRELOAD` 遮蔽 `c10_npu::` 符号**无效** —— 真库内部调用
**不走 PLT**（`NPUGuardImpl::setDevice` → 内部 `LazySetDevice` → `aclrtSetDevice`
报 **107001 Invalid device ID**，无 `/dev/davinci*`）。⟹ 真库必须**完全不参与**。

代价：11 个符号自己补（见 `../fake_libtorch_npu/`）。

### 3. 生成器必须跳过 `#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 块

真源码里 **11 个 op**（`get_masked_input_and_mask` / `bgmv_*` / `sgmv_*` /
`mla_preprocess` / `batch_matmul_transpose` / `swap_blocks` 等 ATB/LoRA 族）
在该 `#ifdef` 内注册 —— **真库编译时该宏未定义**（`nm -D` 查不到这些符号）
⟹ 桥里也**不能引用**（否则「was not declared」）。`gen_dual_key_bridge.py`
用 `_live_regions()` 做极简 ifdef 感知解析。

### 4. 函数引用形式：裸名为主、同名时显式限定

- 多数 op 函数定义在 `torch_binding.cpp:70` 的**匿名 namespace** ⟹ **不可用限定名**，
  须裸名（同 TU 内可见 —— 这正是 `#include` 真源码的原因）
- 少数（如 `transpose_kv_cache_by_block`）在 `vllm_ascend::` ⟹ 裸名靠 `using namespace` 可见
- ★若同名函数**也**在 `vllm_ascend::meta::`（`torch_binding_meta.cpp`）
  ⟹ 裸名 ambiguous，生成器改为显式 `vllm_ascend::X`

### 5. ★加载顺序互斥（会 `terminate`）

本 `.so` 内含真源码的 `TORCH_LIBRARY(_C_ascend, ops)`（DEF schema + PrivateUse1 IMPL）。
torch 规定**同一 namespace 只能有一个 `TORCH_LIBRARY`** ⟹ 与 mock 的 Python DEF
（`mock_torch_npu/ops.py` 的 `torch.library.Library("_C_ascend", "DEF")`）**冲突即 terminate**。

⟹ 本 `.so` 在场时，mock 侧**不再 DEF/IMPL** `_C_ascend`。
运行时由 `mock_torch_npu/ascend_c_ops_bridge.py` 在本 `.so` 加载成功后
**禁用** `ops.py` 的原注册路径。

### 6. 运行期加载 3 件

```bash
export LD_LIBRARY_PATH=<mock>/fake_libtorch_npu:<mock>/fake_libopapi:\
<mock>/fake_libascendcl:<mock>/fake_libacl_rt:$SITE/torch/lib:<CANN>/lib64
export LD_PRELOAD=<mock>/fake_libtorch_npu/libtorch_npu.so:\
<mock>/fake_libascendcl/libascendcl.so
```

★`LD_PRELOAD` 是必需的：产物 NEEDED 里**没有** `libascendcl.so`
（`--unresolved-symbols=ignore-all` 让 as-needed 剔除了 `-lascendcl`）
⟹ `aclGetRecentErrMsg` 等 acl 符号须显式预载。

## 验证

```bash
cd <mock>/mock_packages/vllm_ascend_C_meta && ./build.sh
# 期望尾部：OK: 56 op 双 key + host 逻辑已编译

# 端到端 + 反证
python3 /tmp/t4.py   # 见 README 末段脚本
```

**实测输出**：

```
=== 正例 ===
  y (2, 4096) post (2, 4) comb (2, 4, 4)
=== 反证1: x float32 ===   ✓ x's dtype should be BFLOAT16.
=== 反证2: x 2D ===        ✓ Input tensor x's dim num should be 3 or 4, actual 2.
=== 反证3: hc_fn bf16 ===  ✓ hc_fn's dtype should be FLOAT32.
```

★反证的价值：这三条错误文本**逐字来自真源码的 `TORCH_CHECK`**
（`torch_binding.cpp` 的 `check_hc_pre_shape_and_dtype`）⟹ 证明**真 vllm C++ 代码在跑**，
而不是 Python 替身。

## 合规性（对齐 CLAUDE.md）

- **真源码 0 修改**：`torch_binding.cpp` / `torch_binding_meta.cpp` 逐字节未动
- **无 `if is_mock` 分支**：桥文件与 `.so` 内无任何运行期 mock 判定
- **同一函数对象双 key**：`kPrivateUse1` 与 `kCPU` 指向同一 `&fn`
- **host 真跑 / 硬件 mock**：`TORCH_CHECK` + `at::empty` 真执行，
  仅 `EXEC_NPU_CMD` 走假 opapi（对齐「混合型 op 逐 op 判」硬边界）
- **不加载 CANN**：真 `libtorch_npu.so` 与真 `libascendcl.so` 均不参与
- **通用逼真度**：真源码升级后重跑 `build.sh` 自动跟进
  （对齐 memory `mock_910b_qemu_generic_test_env`）