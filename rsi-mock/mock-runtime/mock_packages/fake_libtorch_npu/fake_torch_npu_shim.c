/* fake_torch_npu_shim.c — mock 用的极小 `libtorch_npu.so` 替身（F19 方案 B）。

## 为什么需要（容器内亲验，2026-09-20）

真 `vllm_ascend_C.so` 编译后**只剩 7 个 torch_npu 运行期符号未决**
（`nm -DC --undefined-only` 实测）：

    c10_npu::getCurrentNPUStream(signed char)
    c10_npu::NPUStream::stream() const
    c10_npu::NPUStream::stream(bool) const
    c10_npu::impl::NPUGuardImpl::{ctor,exchangeDevice,getDevice,uncheckedSetDevice}

真 `libtorch_npu.so` 在 mock 容器内**可 dlopen**（实测 OK），但一旦走到
`c10_npu::getCurrentNPUStream()` 就进 `initGlobalStreamState`
→ `aclrtCreateStreamWithConfig` → **107002（context is empty）**
（无 `/dev/davinci*` ⟹ 无 ACL context）。

⟹ 本 shim 用**最小等价实现**覆盖这 7 个符号：stream 返回**非空哑句柄**、
device 恒 0、guard 操作 no-op。使 `EXEC_NPU_CMD` 能走到「查 opapi 符号」那步，
而**不触碰真 NPU 运行时**（对齐「不加载 CANN」）。

## 为什么用 C 函数 + mangled 汇编标签

`NPUGuardImpl` 继承 `c10::impl::DeviceGuardImplInterface`（**29 个纯虚函数**）。
用 C++ 定义该类必须实现全部 29 个（否则编译期「未实现纯虚」报错），
而 `torch_binding.cpp` 实际只调 **4 个**。故：
- 函数体用**普通 C 函数**（编译器生成正确 PIC 代码，避免 adrp 重定位问题）
- 函数名用 `__asm__("<mangled>")` 标签挂到 C++ mangled 名上

## ABI 依据（aarch64 AAPCS64）

- `c10::Stream` = 2×uint64（`StreamId` + 打包的 `DeviceType|DeviceIndex`）
  ⟹ **16 字节**，按值返回走 **x0/x1**（非 sret）
- `c10::Device` = 8 字节（`DeviceType`(int8) + `DeviceIndex`(int8) 打包成 `int16`
  再补齐）⟹ 按值返回走 **x0**
- `aclrtStream` = `void*` ⟹ x0

## 语义（为何合规）

- 真环境：这些符号由真 `libtorch_npu.so` 提供（占真 HBM stream/device）
- mock 环境：设备句柄是**哑值**，`EXEC_NPU_CMD` 的实际结果由**假 opapi** 决定
  （对齐 C10「显存是逻辑记账值」+ 方案 B「硬件副作用可 mock」）
- **host 侧 C++ 逻辑（`TORCH_CHECK` 校验 + `at::empty` 分配）不在本文件**
  —— 它们真跑在 `torch_binding.cpp` 里（同 `libdual.so`），符合 CLAUDE.md
  「混合型 op 逐 op 判：host 逻辑真跑、硬件下沉走假 opapi」硬边界。
*/

#include <stdint.h>

/* 哑句柄：地址非 NULL ⟹ 不会被判「设备未初始化」 */
static int64_t g_dummy_stream = 0;
static int64_t g_dummy_device = 0;

/* c10_npu::getCurrentNPUStream(signed char) → NPUStream
 *
 * ★ABI（容器内实测 + 头文件确认，2026-09-20）：
 *   `c10_npu::NPUStream` 只含一个私有成员 `c10::Stream stream_`（`NPUStream.h:113`）；
 *   `c10::Stream` = { `c10::Device device_`(2B，含 DeviceType int8 + DeviceIndex int8)
 *                     , `StreamId id_`(int64) } ⟹ **16 字节**（`Stream.h:171` + `:100-108`）。
 *   aarch64 AAPCS64：16 字节按值返回走 **x0/x1 寄存器**（非 sret 指针）⟹
 *   返回 `{ x0 = device_(低 2 字节), x1 = id_ }`。
 *
 * ★为什么返回「全零 device + id=0」是安全的：
 *   `EXEC_NPU_CMD` 唯一的用点是 `getCurrentNPUStream().stream()` 取一个
 *   `aclrtStream` 哑句柄（下面 `stream()` 桩直接忽略 self、返回固定地址）。
 *   device_type=0（CPU）是**合法枚举**，不会触发 `isValidDeviceType` TORCH_CHECK。
 */
struct tvm_npu_stream_16 { int64_t device; int64_t id; };

static struct tvm_npu_stream_16 g_cur_stream = { 0, 0 };

struct tvm_npu_stream_16 getCurrentNPUStream_impl(int8_t device_index)
{
    (void)device_index;
    return g_cur_stream;   /* x0=device（0=CPU 合法）, x1=id（0） */
}
__asm__(".global _ZN7c10_npu19getCurrentNPUStreamEa\n"
        ".set _ZN7c10_npu19getCurrentNPUStreamEa, getCurrentNPUStream_impl\n");

/* c10_npu::NPUStream::stream() const → aclrtStream (void*) */
void *npu_stream_stream_impl(const void *self)
{
    (void)self;
    return (void *)&g_dummy_stream;
}
__asm__(".global _ZNK7c10_npu9NPUStream6streamEv\n"
        ".set _ZNK7c10_npu9NPUStream6streamEv, npu_stream_stream_impl\n");

/* c10_npu::NPUStream::stream(bool) const → aclrtStream (void*) */
void *npu_stream_stream_bool_impl(const void *self, int need_empty)
{
    (void)self; (void)need_empty;
    return (void *)&g_dummy_stream;
}
__asm__(".global _ZNK7c10_npu9NPUStream6streamEb\n"
        ".set _ZNK7c10_npu9NPUStream6streamEb, npu_stream_stream_bool_impl\n");

/* c10_npu::impl::NPUGuardImpl::NPUGuardImpl(c10::DeviceType) — ctor, no-op */
void npu_guard_ctor_impl(void *self, int8_t device_type)
{
    (void)self; (void)device_type;
}
__asm__(".global _ZN7c10_npu4impl12NPUGuardImplC1EN3c1010DeviceTypeE\n"
        ".set _ZN7c10_npu4impl12NPUGuardImplC1EN3c1010DeviceTypeE, npu_guard_ctor_impl\n");

/* NPUGuardImpl::getDevice() const → c10::Device (8B, x0) — 恒 device 0 */
int64_t npu_guard_get_device_impl(const void *self)
{
    (void)self;
    return (int64_t)(uintptr_t)&g_dummy_device & 0;   /* device 0 */
}
__asm__(".global _ZNK7c10_npu4impl12NPUGuardImpl9getDeviceEv\n"
        ".set _ZNK7c10_npu4impl12NPUGuardImpl9getDeviceEv, npu_guard_get_device_impl\n");

/* NPUGuardImpl::uncheckedSetDevice(c10::Device) const noexcept — no-op */
void npu_guard_set_device_impl(const void *self, int64_t device)
{
    (void)self; (void)device;
}
__asm__(".global _ZNK7c10_npu4impl12NPUGuardImpl18uncheckedSetDeviceEN3c106DeviceE\n"
        ".set _ZNK7c10_npu4impl12NPUGuardImpl18uncheckedSetDeviceEN3c106DeviceE, npu_guard_set_device_impl\n");

/* NPUGuardImpl::exchangeDevice(c10::Device) const → c10::Device — 返回入参 */
int64_t npu_guard_exchange_device_impl(const void *self, int64_t device)
{
    (void)self;
    return device;
}
__asm__(".global _ZNK7c10_npu4impl12NPUGuardImpl14exchangeDeviceEN3c106DeviceE\n"
        ".set _ZNK7c10_npu4impl12NPUGuardImpl14exchangeDeviceEN3c106DeviceE, npu_guard_exchange_device_impl\n");

/* ★F19 补：`NPUGuardImpl::setDevice(c10::Device) const`（**非** unchecked 版）。
 *
 * 为什么必须补（容器内实测，2026-09-20）：
 *   仅遮蔽 `uncheckedSetDevice` 时，真 `libtorch_npu.so` 里
 *   `NPUGuardImpl::setDevice` → `LazySetDevice`（`NPUFunctions.cpp:366`）
 *   → `SetDevice` → aclrtSetDevice 报
 *   ``err 107001 Invalid device ID``（无 /dev/davinci*）。
 *   ⟹ 真库内部**交叉调用链**绕不过去，必须把入口 setDevice 也遮蔽。
 *   ★与 `uncheckedSetDevice` 同为 no-op：mock 下 device 恒 0，无副作用。 */
void npu_guard_set_device_absent_impl(const void *self, int64_t device)
{
    (void)self; (void)device;
}
__asm__(".global _ZNK7c10_npu4impl12NPUGuardImpl9setDeviceEN3c106DeviceE\n"
        ".set _ZNK7c10_npu4impl12NPUGuardImpl9setDeviceEN3c106DeviceE, npu_guard_set_device_absent_impl\n");

/* ★F19 补：`c10_npu::SetDevice(signed char)` 与 `c10_npu::MaybeSetDevice(signed char)`
 *   —— 上面两条链的**最终落点**（`NPUFunctions.cpp:366` 区域）。
 *   真签名：`void SetDevice(c10::DeviceIndex)` / `void MaybeSetDevice(c10::DeviceIndex)`。
 *   （`nm -DC` 确认真库导出这两个符号，inline 未定的 `LazySetDevice` 是内部函数。） */
void c10_npu_set_device_impl(int8_t device)
{
    (void)device;
}
__asm__(".global _ZN7c10_npu9SetDeviceEa\n"
        ".set _ZN7c10_npu9SetDeviceEa, c10_npu_set_device_impl\n");

void c10_npu_maybe_set_device_impl(int8_t device)
{
    (void)device;
}
__asm__(".global _ZN7c10_npu14MaybeSetDeviceEa\n"
        ".set _ZN7c10_npu14MaybeSetDeviceEa, c10_npu_maybe_set_device_impl\n");

/* ===== at_npu::native::OpCommand 桩（F19 建立；★F44 修正「空跑」误判）=====
 *
 * 为什么需要：`at_npu::native::OpCommand` 是 `libtorch_npu.so` 的类型，
 * 而本 shim 让真库**完全不参与**（理由见本段末尾）⟹ 它的
 * ctor/dtor/Name/SetCustomHandler/Run 四个符号**必须由本 shim 提供**，
 * 否则 `libvllm_ascend_C.so` 的 `RTLD_NOW` 检查失败。
 *
 * ★★F44 修正（容器内亲验，2026-09-21）—— 原注释称「只有 5 个 LoRA op 用它、
 *    DSV4 前向永不执行 ⟹ 空跑即可」，**这是错误假设**：
 *
 *    `EXEC_NPU_CMD` 宏（`op_api_common.h:745-748`）**每一个**下沉到 AI Core
 *    的算子都走这条路：
 *
 *        at_npu::native::OpCommand cmd;
 *        cmd.Name(#aclnn_api);
 *        cmd.SetCustomHandler(acl_call);   // acl_call 里调 libopapi 的执行函数
 *        cmd.Run();                        // ★真机在此**执行命令下发**
 *
 *    ⟹ 原桩 `Run()` 空跑 ⟹ `acl_call` **从未被执行** ⟹ 假 libopapi 的
 *    `aclnnXxx`（4 参执行函数）**从未被调用** ⟹ 输出张量保持 `at::empty`
 *    的未初始化值 ⟹ 下游 `token_dispatcher.py:393` `expert_map[topk_ids]`
 *    越界（`IndexError: index 1979647344 ...`）。
 *
 *    铁证（探针实测）：`aclCreateTensor` 被调 6 次、`...GetWorkspaceSize`
 *    被调，但 `aclnnMoeGatingTopKHash` 的探针**一次都没打印**。
 *
 * ## 修正后的语义：`SetCustomHandler` 存 handler，`Run()` **真调用它**
 *
 * `std::function<int()>` 的 ABI（★实测确认，非推断）：
 * AArch64 AAPCS64 下按值传非平凡类型走 **x8 隐藏指针** ⟹ 本函数的第 2 个
 * 形参 `func` **就是 `std::function` 对象的地址**。其内存布局（libstdc++）：
 *
 *     offset  0 : _M_functor（16 字节，小对象内联 / 否则为堆指针）
 *     offset 16 : _M_manager（函数指针）
 *     offset 24 : _M_invoker（函数指针）★调用它 == 调用这个 std::function
 *
 * 探针实测值（`func=0xffffe20a1be0`）：
 *     words = [0xaaace1ca3580, nil, 0xfffea6a87b84, 0xfffea6a8f3c0]
 *     后两者均为**代码段地址**（_M_manager / _M_invoker）⟹ 布局判断成立。
 *
 * `_M_invoker` 的真实签名是 `int (*)(const _Any_data &)`（`std::function<int()>`
 * 无参、返回 int）⟹ 等价于 `int (*)(const void *)`，**参数就是 functor 地址**
 * （即 `func` 本身）。故调用 = `((int(*)(const void*))invoker)(func)`。
 *
 * ## 为什么用全局槽位（而非 `OpCommand` 成员）
 *
 * 本 shim 是**纯 C**，且 `OpCommand` 的真实布局由 `.so` 编译期的真头文件决定
 * （`sizeof(OpCommand)` 在调用方栈上预留）⟹ **绝不能**把 self 当自有结构体
 * 访问成员（布局不符会踩坏栈）。用**全局槽位**存指针是零 ABI 风险的做法。
 * ★安全性依据：`EXEC_NPU_CMD` 里 `SetCustomHandler` 与 `Run()` 在**同一线程
 * 紧邻调用**，且 V1 engine 单 worker 串行执行 kernel ⟹ 不会跨线程覆盖。
 *
 * ★F19 遗留的真实原因（为什么不链接真 `libtorch_npu.so`）：容器实测
 *   `LD_PRELOAD` 遮蔽 c10_npu 符号**无效** —— 真库内部调用不走 PLT
 *   （`NPUGuardImpl::setDevice` → 内部 `LazySetDevice`），
 *   仍会 `aclrtSetDevice` 报 107001（Invalid device ID，无 /dev/davinci*）。
 *   ⟹ 必须让真库**完全不参与**，代价是自己补齐这 4 个符号。
 */
void *op_command_ctor(void *self)
{
    return self;   /* 返回 this（构造调用方按 sizeof(OpCommand) 预留了栈空间） */
}
__asm__(".global _ZN6at_npu6native9OpCommandC1Ev\n"
        ".set _ZN6at_npu6native9OpCommandC1Ev, op_command_ctor\n");

void *op_command_name(void *self, const void *name)
{
    (void)name;
    return self;   /* 返回 OpCommand&（链式调用契约） */
}
__asm__(".global _ZN6at_npu6native9OpCommand4NameERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE\n"
        ".set _ZN6at_npu6native9OpCommand4NameERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE, op_command_name\n");

/* ★F44：handler 槽位（`std::function` 对象地址）。见上方「为什么用全局槽位」。 */
static const void *g_op_command_handler = 0;

void *op_command_set_custom_handler(void *self, const void *func)
{
    g_op_command_handler = func;   /* ★F44：真存下来（原为 `(void)func` 丢弃） */
    return self;
}
__asm__(".global _ZN6at_npu6native9OpCommand16SetCustomHandlerESt8functionIFivEE\n"
        ".set _ZN6at_npu6native9OpCommand16SetCustomHandlerESt8functionIFivEE, op_command_set_custom_handler\n");

void op_command_run(void *self)
{
    (void)self;
    /* ★F44：真调用 handler —— `std::function<int()>` 的 `_M_invoker`
     *   位于对象偏移 24（实测确认），签名等价 `int (*)(const void *)`。 */
    if (g_op_command_handler != 0) {
        typedef int (*invoker_fn)(const void *);
        const unsigned long *words = (const unsigned long *)g_op_command_handler;
        invoker_fn invoke = (invoker_fn)words[3];   /* offset 24 = _M_invoker */
        if (invoke != 0) {
            (void)invoke(g_op_command_handler);     /* 参数 = functor 地址 */
        }
        g_op_command_handler = 0;   /* 用完即清（对齐"一次性命令"语义） */
    }
}
__asm__(".global _ZN6at_npu6native9OpCommand3RunEv\n"
        ".set _ZN6at_npu6native9OpCommand3RunEv, op_command_run\n");

/* ★F19 补：`OpCommand::~OpCommand()`（**必须**，容器实测 segfault 根因）。
 *
 * 为什么必须补（`nm -C` + `addr2line` 实证，2026-09-20）：
 *   只补 ctor/Name/SetCustomHandler/Run 时，调用点 `OpCommand cmd;` 在**作用域
 *   退出**会调析构 → 未决 → 由真库实现（`delete aclCmds`）→ 而我们的 ctor 桩
 *   未初始化 `aclCmds`（栈上是垃圾值）⟹
 *   ``SIGSEGV at PC=libdual2.so+0xe7d54 (= ~OpCommand) fault_addr=0x5178``。
 *   ⟹ 必须把析构也桩掉（no-op）。 */
void op_command_dtor(void *self)
{
    (void)self;
}
__asm__(".global _ZN6at_npu6native9OpCommandD1Ev\n"
        ".set _ZN6at_npu6native9OpCommandD1Ev, op_command_dtor\n");
__asm__(".global _ZN6at_npu6native9OpCommandD2Ev\n"
        ".set _ZN6at_npu6native9OpCommandD2Ev, op_command_dtor\n");
/* ============================================================================
 * ★v0.30 适配补丁（2026-10-10）：v0.30 的 `torch_binding.cpp` 及其新 op
 *   （`situ_mx_quant` / `gmm_dequant_situ_quant` / `grouped_matmul_situ_quant` /
 *   `k2q_csr` 等）**新引入** 7 个 torch_npu 运行期符号，v0.23 的 shim 未覆盖
 *   ⟹ v0.30 重编的 `libvllm_ascend_C.so` dlopen 时报
 *   `undefined symbol: _ZN7c10_npu9GetDeviceEPi`（实测）。
 *
 * 新引入的 7 个（`nm -D -u` 差集实测）：
 *   c10_npu::GetDevice(int*)                                   -> int
 *   c10_npu::current_device()                                  -> int
 *   at_npu::native::get_npu_format(at::Tensor const&)          -> int64_t
 *   at_npu::native::npu_format_cast(at::Tensor const&, long)   -> at::Tensor (x0)
 *   at_npu::native::custom_ops::get_npu_format(at::Tensor const&)         -> int64_t
 *   at_npu::native::custom_ops::npu_format_cast(at::Tensor const&, long,
 *                              std::optional<long>, std::optional<long>) -> at::Tensor
 *   at_npu::native::from_blob(void*, ArrayRef<long>, ArrayRef<long>, long,
 *               std::function<void(void*)> const&, TensorOptions,
 *               std::optional<Device>)                          -> at::Tensor (x0)
 *
 * ★语义（对齐内存「C10 显存是逻辑记账值」+ 方案 B「硬件副作用可 mock」）：
 *   - device 恒 0（合法枚举），format 恒 `ACL_FMT_ND`(=0，ND 是"天然格式"）。
 *   - `npu_format_cast` 语义 = "把张量转成目标 ACL 格式"；ND 下**无变换**
 *     ⟹ mock 返回**入参张量本身**（passthrough；调用点均是
 *     `get_npu_format(x)==ACL_FMT_ND ? x : cast(x,ND)`，ND 分支根本不调 cast）。
 *   - `from_blob` 需要真 TensorImpl 才能构造 ⟹ C 桩**无法等价**；返回空
 *     intrusive_ptr。★仅在**非 DSV4** 新 op（situ_quant 族）里被用到，DSV4
 *     路径不触达 ⟹ 只为链接满足，不在本轮 E2E 被调用（如后续轮到那些 op，
 *     应在 mock Python 侧拦截而非靠此桩）。
 *
 * ★ABI：`at::Tensor` = `c10::intrusive_ptr<TensorImpl>` = **8 字节**（裸指针）
 *   ⟹ 按值返回在 **x0**；入参 `at::Tensor const&` 的**头 8 字节**即其内部指针。
 * ==========================================================================*/

/* c10_npu::GetDevice(int*) -> int  (aclError) */
int c10_npu_get_device_impl(int *out)
{
    if (out != 0) { *out = 0; }
    return 0;   /* ACL_SUCCESS */
}
__asm__(".global _ZN7c10_npu9GetDeviceEPi\n"
        ".set _ZN7c10_npu9GetDeviceEPi, c10_npu_get_device_impl\n");

/* c10_npu::current_device() -> int */
int c10_npu_current_device_impl(void)
{
    return 0;
}
__asm__(".global _ZN7c10_npu14current_deviceEv\n"
        ".set _ZN7c10_npu14current_deviceEv, c10_npu_current_device_impl\n");

/* at_npu::native::get_npu_format(at::Tensor const&) -> int64_t */
int64_t at_npu_get_npu_format_impl(const void *tensor)
{
    (void)tensor;
    return 0;   /* ACL_FMT_ND */
}
__asm__(".global _ZN6at_npu6native14get_npu_formatERKN2at6TensorE\n"
        ".set _ZN6at_npu6native14get_npu_formatERKN2at6TensorE, at_npu_get_npu_format_impl\n");

/* at_npu::native::custom_ops::get_npu_format(at::Tensor const&) -> int64_t */
int64_t at_npu_custom_ops_get_npu_format_impl(const void *tensor)
{
    (void)tensor;
    return 0;   /* ACL_FMT_ND */
}
__asm__(".global _ZN6at_npu6native10custom_ops14get_npu_formatERKN2at6TensorE\n"
        ".set _ZN6at_npu6native10custom_ops14get_npu_formatERKN2at6TensorE, at_npu_custom_ops_get_npu_format_impl\n");

/* at_npu::native::npu_format_cast(at::Tensor const&, long) -> at::Tensor (x0)
 *   passthrough：入参张量内部指针 = 其首 8 字节。 */
void *at_npu_npu_format_cast_impl(const void *tensor, int64_t target_fmt)
{
    (void)target_fmt;
    if (tensor == 0) { return 0; }
    return *(void *const *)tensor;   /* 返回同一 TensorImpl（ND 下无变换） */
}
__asm__(".global _ZN6at_npu6native15npu_format_castERKN2at6TensorEl\n"
        ".set _ZN6at_npu6native15npu_format_castERKN2at6TensorEl, at_npu_npu_format_cast_impl\n");

/* at_npu::native::custom_ops::npu_format_cast(at::Tensor const&, long,
 *        optional<long>, optional<long>) -> at::Tensor (x0)  —— passthrough。 */
void *at_npu_custom_ops_npu_format_cast_impl(const void *tensor, int64_t fmt,
                                             const void *opt1, const void *opt2)
{
    (void)fmt; (void)opt1; (void)opt2;
    if (tensor == 0) { return 0; }
    return *(void *const *)tensor;
}
__asm__(".global _ZN6at_npu6native10custom_ops15npu_format_castERKN2at6TensorElSt8optionalIlES7_\n"
        ".set _ZN6at_npu6native10custom_ops15npu_format_castERKN2at6TensorElSt8optionalIlES7_, at_npu_custom_ops_npu_format_cast_impl\n");

/* at_npu::native::from_blob(void*, ArrayRef<long>, ArrayRef<long>, long,
 *        std::function<void(void*)> const&, TensorOptions, optional<Device>)
 *      -> at::Tensor (x0)
 *   ★无法在 C 桩里构造真 TensorImpl ⟹ 返回空指针（non-DSV4 路径专用）。 */
void *at_npu_from_blob_impl(void *data, const void *sizes, const void *strides,
                            int64_t storage_offset, const void *deleter,
                            const void *opts, const void *device)
{
    (void)data; (void)sizes; (void)strides; (void)storage_offset;
    (void)deleter; (void)opts; (void)device;
    return 0;
}
__asm__(".global _ZN6at_npu6native9from_blobEPvN3c108ArrayRefIlEES4_lRKSt8functionIFvS1_EERKNS2_13TensorOptionsESt8optionalINS2_6DeviceEE\n"
        ".set _ZN6at_npu6native9from_blobEPvN3c108ArrayRefIlEES4_lRKSt8functionIFvS1_EERKNS2_13TensorOptionsESt8optionalINS2_6DeviceEE, at_npu_from_blob_impl\n");
