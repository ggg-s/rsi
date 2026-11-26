# fake_libtorch_npu — 极小 `libtorch_npu.so` 替身（F19 / 方案 B）

## 一句话

让**真 vllm-ascend C++ host 逻辑**（`csrc/torch_binding.cpp` 的 `TORCH_CHECK` 校验
+ `at::empty` 输出分配）能在**无 NPU 驱动**的 mock 容器里原样运行，
而**不加载真 CANN / 不触碰真 device**。

## 为什么需要（容器内亲验，2026-09-20）

DSV4 前向每层必调 `torch.ops._C_ascend.npu_hc_pre_v2`（真源码 `deepseek_v4.py:971`），
它属 **30 个「host-check op」** 之一 —— 这些 op 的 schema **从未在 mock 侧 DEF**，
故报 `AttributeError: '_OpNamespace' '_C_ascend' object has no attribute 'npu_hc_pre_v2'`（F19）。

真实现 `npu_hc_pre_v2_npu`（`torch_binding.cpp:1577`）是**混合型**：

| 段 | 内容 | mock 处置 | 依据 |
|---|---|---|---|
| ① host 校验 | `check_hc_pre_shape_and_dtype`（`TORCH_CHECK`） | **真跑** | CLAUDE.md「C/C++ CPU 检查=真实业务逻辑，禁 mock」 |
| ② host 分配 | `construct_hc_pre_output_tensor`（`at::empty` 按输入 shape） | **真跑** | 同上（下游 `hc_post` 消费其 shape 契约） |
| ③ 硬件计算 | `EXEC_NPU_CMD(aclnnHcPre, ...)` | 走**假 opapi** | 方案 B「硬件副作用可 mock」 |

①② 就在 `torch_binding.cpp` 里 ⟹ 必须把该文件**编出来真跑**。
但它**剩 11 个运行期符号未决**（`nm -DC --undefined-only` 实测），本 shim 提供：

- **7 个 `c10_npu::`**：`getCurrentNPUStream` / `NPUStream::stream()` / `stream(bool)`
  / `NPUGuardImpl::{ctor, getDevice, uncheckedSetDevice, exchangeDevice, setDevice}` / `SetDevice` / `MaybeSetDevice`
- **4 个 `at_npu::native::OpCommand`**：`ctor` / `dtor` / `Name` / `SetCustomHandler` / `Run`

## 为什么用同名 `libtorch_npu.so`

`vllm_ascend_C` 的 host 版（`libvllm_ascend_C.so`，见 `../vllm_ascend_C_meta/`）
**不链接真 `libtorch_npu.so`**（实测 `LD_PRELOAD` 遮蔽 c10_npu 符号**无效**：
真库内部调用不走 PLT —— `NPUGuardImpl::setDevice` → 内部 `LazySetDevice`
→ `aclrtSetDevice` 报 107001「Invalid device ID」，无 `/dev/davinci*`）。

⟹ 真库必须**完全不参与**，代价是自己补齐那 11 个符号。
本 shim 命名为 `libtorch_npu.so` 并置于 `LD_LIBRARY_PATH` 首位，
使 `torch.ops.load_library` 的 `RTLD_NOW` 符号检查能解析到它。

## 为什么用 C 函数 + mangled 汇编标签

- `c10_npu::impl::NPUGuardImpl` 继承 `c10::impl::DeviceGuardImplInterface`
  （**29 个纯虚函数**）。用 C++ 定义该类必须实现全部 29 个（否则「未实现纯虚」编译错），
  而 `torch_binding.cpp` 实际只调 4 个 ⟹ 改用 `__asm__(".set <mangled>, <cfunc>")`
  把普通 C 函数挂到 C++ mangled 名上，绕开类定义。
- **函数体必须是真 C 函数**（不能用 `.global` + 内联汇编裸实现）：
  aarch64 PIC 下 `adrp` 对 extern 全局符号的重定位会报
  `R_AARCH64_ADR_PREL_PG_HI21 ... can not be used when making a shared object`。

## ABI 依据（aarch64 AAPCS64）

| 类型 | 大小 | 返回寄存器 | 依据 |
|---|---|---|---|
| `c10::Stream` | 16B（`Device`(2B) + `StreamId`(int64)） | **x0 / x1** | `c10/core/Stream.h:100-108` |
| `c10::Device` | 8B（`DeviceType` int8 + `DeviceIndex` int8，补齐） | **x0** | `c10/core/Device.h:171-172` |
| `aclrtStream` | `void*` | **x0** | — |

`NPUStream` 只含一个 `c10::Stream stream_`（`NPUStream.h:113`）。

## 踩坑记录（务必保留）

1. **`~OpCommand()` 必须补** —— 只补 ctor 时，`OpCommand cmd;` 作用域退出调析构
   → 未决 → 真库实现 `delete aclCmds` → 而我们的 ctor 桩没初始化该成员（栈垃圾值）⟹
   `SIGSEGV at libdual2.so+0xe7d54 (~OpCommand) fault_addr=0x5178`。
   定位手段：自写 `SIGSEGV` handler 打印 `uc_mcontext.pc`，再对照 `/proc/self/maps`
   找所属库 + `addr2line` 得符号。
2. **`getCurrentNPUStream` 返回 16B** —— 早期版本按 `int64_t*` 返回只填 x0，
   x1 未初始化 ⟹ 下游 `device_type()` 读到垃圾值 → segfault。
   现用 16B struct 按值返回（device=0 是**合法枚举** CPU，不会触发
   `isValidDeviceType` 的 `TORCH_CHECK`）。
3. **`setDevice` / `SetDevice` / `MaybeSetDevice` 都要补**（不只是 `uncheckedSetDevice`）
   —— 真库内部链会绕过 PD_PRELOAD 遮蔽。

## 验证（容器内）

```bash
cd /mock_910b/mock_packages/fake_libtorch_npu && ./build.sh
# 期望：c10_npu 符号 >= 7 / at_npu 符号 >= 4

# 端到端（配合 ../fake_libopapi + ../vllm_ascend_C_meta）
python3 -c "
import ctypes, torch
ctypes.CDLL('/mock_910b/mock_packages/fake_libtorch_npu/libtorch_npu.so', mode=ctypes.RTLD_GLOBAL)
torch.ops.load_library('/mock_910b/mock_packages/vllm_ascend_C_meta/libvllm_ascend_C.so')
ns = torch.ops._C_ascend
y, post, comb = ns.npu_hc_pre_v2(
    torch.randn(2,4,4096, dtype=torch.bfloat16),
    torch.randn(24,16384, dtype=torch.float32),
    torch.randn(3, dtype=torch.float32),
    torch.randn(24, dtype=torch.float32), 4, 20, 1e-6, 1e-6)
print(y.shape, post.shape, comb.shape)   # → (2,4096) (2,4) (2,4,4)
"
```