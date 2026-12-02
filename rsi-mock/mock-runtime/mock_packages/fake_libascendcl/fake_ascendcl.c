/* 假 libascendcl.so: 承接 vllm_ascend_C.so 的 P1/P2/P4 调用（doc 34 §1.4）。
 *
 * 纯 C（无 C++ 依赖），导出 5 个符号：
 *   aclrtMemcpyAsync / aclrtMemcpyBatchAsync / aclGetDeviceCapability
 *   / aclrtGetDevice / aclrtLaunchHostFunc
 *
 * 语义原则（对齐 SR7「行为与真 910B 一致」）：
 *   - 搬移类（Memcpy*）真实执行同机内存搬移，让上层读到正确数据；
 *   - 查询类返回稳定 mock 值；
 *   - 所有入口写 /tmp/mock_acl_ledger.log 记账（供校验器/门① 计数读取）。
 */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ACL_API __attribute__((visibility("default")))

/* 记账（MVP：写文件；后续可换 shm ring buffer 供校验器读） */
static void mock_record(const char *op, uint64_t bytes) {
    FILE *f = fopen("/tmp/mock_acl_ledger.log", "a");
    if (f) {
        fprintf(f, "%s %llu\n", op, (unsigned long long)bytes);
        fclose(f);
    }
}

ACL_API int aclrtMemcpyAsync(void *dst, uint64_t destMax, const void *src,
                             uint64_t count, uint32_t kind, void *stream) {
    (void)destMax;
    (void)kind;
    (void)stream;
    mock_record("aclrtMemcpyAsync", count);
    if (count > 0 && dst && src) {
        /* mock 语义：同机内存拷贝（真硬件为 D2H/H2D 异步搬运） */
        memcpy(dst, src, (size_t)count);
    }
    return 0; /* ACL_SUCCESS */
}

/* 真签名（10 参，权威 = huawei_runtime_ref/.../acl_rt.h:4269 + 反编译 libascendcl.analysis.md:112）：
 *   aclrtMemcpyBatchAsync(void **dsts, size_t *destMaxs, void **srcs, size_t *sizes,
 *                         size_t numBatches, aclrtMemcpyBatchAttr *attrs,
 *                         size_t *attrsIndexes, size_t numAttrs,
 *                         size_t *failIndex, aclrtStream stream)
 * 语义（反编译结论）：循环对每对 (dsts[i], srcs[i], sizes[i]) memcpy；
 *   *failIndex = numBatches 表示无失败。
 * 调用点：csrc/torch_binding.cpp:211~215（swap_blocks_batch，注意 dest_maxs 复用 size_arr）。
 *
 * attrs/attrsIndexes/numAttrs 本 mock 忽略（真语义为 srcLoc/dstLoc 内存位置描述，
 * 对同机 memcpy 无行为影响）——见 libascendcl.analysis.md:315 遗留未决点。
 */
ACL_API int aclrtMemcpyBatchAsync(void **dsts, size_t *destMaxs, void **srcs,
                                  size_t *sizes, size_t numBatches, void *attrs,
                                  size_t *attrsIndexes, size_t numAttrs,
                                  size_t *failIndex, void *stream) {
    (void)destMaxs;
    (void)attrs;
    (void)attrsIndexes;
    (void)numAttrs;
    (void)stream;

    size_t total = 0;
    for (size_t i = 0; i < numBatches; i++) {
        size_t sz = (sizes != NULL) ? sizes[i] : 0;
        total += (uint64_t)sz;
        if (sz > 0 && dsts && srcs && dsts[i] && srcs[i]) {
            memcpy(dsts[i], srcs[i], sz);
        }
    }
    mock_record("aclrtMemcpyBatchAsync", (uint64_t)total);

    /* 反编译语义：无失败时 *failIndex 置为 numBatches */
    if (failIndex) *failIndex = numBatches;
    return 0;
}

/* ★真符号名 = `aclGetDeviceCapability`（无 rt 前缀），调用点 torch_binding.cpp:400/453/499/540/586。
 * 真签名（3 参，权威 = acl_rt.h 同族 acl_base_rt.h:408 + 反编译 libascendcl.analysis.md:117）：
 *   aclError aclGetDeviceCapability(uint32_t deviceId, aclDeviceInfo deviceInfo, int64_t *value)
 * 语义（反编译 :305）：按 deviceInfo 查表返回，如 ACL_DEVICE_INFO_VECTOR_CORE_NUM → 48 或 64。
 * ★注意区分：libascendcl.symbols.txt:302 另有 `aclrtGetDeviceCapability`(int32_t, aclrtDevFeatureType, int32_t*)
 *   是**不同函数**；本 mock 承接的是调用点实际使用的 acl* 版本。
 */
ACL_API int aclGetDeviceCapability(uint32_t deviceId, int32_t deviceInfo, int64_t *value) {
    (void)deviceId;
    mock_record("aclGetDeviceCapability", 0);
    if (value) {
        /* aclDeviceInfo 枚举（acl_base_rt.h:221-225）：
         *   ACL_DEVICE_INFO_AI_CORE_NUM = 0 / VECTOR_CORE_NUM = 1 / L2_SIZE = 2
         * mock：vector core 数取 48（910B 典型值；上层仅用它算 grid，非精度相关） */
        switch (deviceInfo) {
            case 1: *value = 48; break;      /* VECTOR_CORE_NUM */
            case 0: *value = 24; break;      /* AI_CORE_NUM */
            default: *value = 0; break;
        }
    }
    return 0;
}

ACL_API int aclrtGetDevice(int32_t *deviceId) {
    mock_record("aclrtGetDevice", 0);
    if (deviceId) *deviceId = 0;
    return 0;
}

ACL_API int aclrtLaunchHostFunc(void *stream, void (*fn)(void *), void *arg) {
    (void)stream;
    mock_record("aclrtLaunchHostFunc", 0);
    if (fn) fn(arg);   /* 同步执行（真硬件为异步回调，mock 取同步保序） */
    return 0;
}

/* ★F19（2026-09-20）：真 `vllm_ascend_C.so` 的 `EXEC_NPU_CMD` 失败路径会调
 *   `aclGetRecentErrMsg()` 取错误文本（实测 `nm -DC --undefined-only` 未决符号之一）。
 *   真签名（0 参，返回 `const char*`，权威 = acl_base_rt.h）。
 *   mock 语义：返回空串（无错误上下文）—— 上层仅把它拼进 TORCH_CHECK 消息，
 *   空串下消息退化为 "..."（不影响控制流；对齐「不加载 CANN」）。 */
ACL_API const char *aclGetRecentErrMsg(void) {
    mock_record("aclGetRecentErrMsg", 0);
    return "";
}
/* ============================================================================
 * ★v0.30 适配补丁（2026-10-10）：v0.30 的 `torch_binding.cpp` 新 op
 *   （`gmm_dequant_situ_quant` / `grouped_matmul_situ_quant` / `k2q_csr` /
 *   `npu_hc_pre_v3` 等）**新调用** 2 个 CANN 符号，v0.23 的假 libascendcl
 *   未覆盖 ⟹ v0.30 重编的 `libvllm_ascend_C.so` dlopen 报
 *   `undefined symbol: aclrtGetDeviceInfo` / `aclrtHostGetDevicePointer`（实测，
 *   逐符号递进暴露）。
 * ==========================================================================*/

/* aclError aclrtGetDeviceInfo(uint32_t deviceId, aclrtDevAttr attr, int64_t *value)
 *   mock 语义：写 0（对齐「不加载 CANN」，C10 显存为逻辑记账值）。 */
ACL_API int aclrtGetDeviceInfo(uint32_t deviceId, int32_t attr, int64_t *value) {
    (void)deviceId;
    (void)attr;
    if (value) { *value = 0; }
    mock_record("aclrtGetDeviceInfo", 0);
    return 0;   /* ACL_SUCCESS */
}

/* aclError aclrtHostGetDevicePointer(void **pDevice, void *pHost, uint32_t flag)
 *   mock 语义：**同一地址**（本机 host/device 同址、无真 HBM ⟹ 对齐
 *   「真搬数据用 shm 中转、不区分 host/device 物理地址」的既有决议）。 */
ACL_API int aclrtHostGetDevicePointer(void **pDevice, void *pHost, uint32_t flag) {
    (void)flag;
    if (pDevice) { *pDevice = pHost; }
    mock_record("aclrtHostGetDevicePointer", 0);
    return 0;   /* ACL_SUCCESS */
}
/* ============================================================================
 * ★AscendDirectTransport（mooncake 真库）补桩（2026-10-24，batch3）：
 *   AscendDirectTransport::initHixl 调 aclrtGetDevice（已有）/aclrtGetCurrentContext
 *   /aclrtCreateStreamWithConfig；AscendPlatform::getLocation 调
 *   aclrtPointerGetAttributes 判 DEVICE/HOST ⟹ probe 内存归类（transport 选择输入）。
 *
 * aclrtPtrAttributes 真布局（acl_rt.h:308-329，CANN 9.1.0 亲读）：
 *   enum aclrtMemLocationType { HOST=0, DEVICE=1, UNREGISTERED=2, MANAGED=3, HOST_NUMA=4 }
 *   typedef struct aclrtMemLocation { uint32_t id; aclrtMemLocationType type; }
 *   typedef struct aclrtPtrAttributes { aclrtMemLocation location; uint32_t pageSize; uint32_t rsv[4]; }
 * 签名：aclError aclrtPointerGetAttributes(const void *ptr, aclrtPtrAttributes *attributes)
 *
 * mock 语义：MOCK_ASCEND_FAKE_NPU=1 ⟹ 全部判 DEVICE（mock KV buffer 视为 NPU 内存
 *   ⟹ AscendPlatform probe 得 "npu:0" ⟹ MTYPE_CUDA ⟹ gpu_to_gpu ⟹ 选 AscendDirect）；
 *   未设 ⟹ HOST（保持 CPU 归类，不动既有路径）。这是「传输执行面贴近真机」的 probe 伪装核心。
 * ==========================================================================*/
ACL_API int aclrtGetCurrentContext(void **ctx) {
    mock_record("aclrtGetCurrentContext", 0);
    static int fake_ctx;
    if (ctx) { *ctx = &fake_ctx; }
    return 0;
}

/* F20（batch3 2026-10-24）：AscendDirectTransport（adxl 通路）用 ——
 *   aclrtGetDeviceCount（allocateLocalSegmentDesc 判定设备数）/
 *   aclrtSetCurrentContext（executor 轮询线程切上下文）。
 * mock 语义：单逻辑 NPU（count=1）/ 上下文无操作（同址）。
 * 真签名：aclError aclrtGetDeviceCount(uint32_t *count)
 *          aclError aclrtSetCurrentContext(aclrtContext ctx) */
ACL_API int aclrtGetDeviceCount(uint32_t *count) {
    mock_record("aclrtGetDeviceCount", 0);
    if (count) { *count = 1; }
    return 0;   /* ACL_SUCCESS */
}

ACL_API int aclrtSetCurrentContext(void *ctx) {
    (void)ctx;
    mock_record("aclrtSetCurrentContext", 0);
    return 0;   /* ACL_SUCCESS */
}ACL_API int aclrtCreateStreamWithConfig(void **stream, uint32_t priority, uint64_t config) {
    (void)priority;
    (void)config;
    mock_record("aclrtCreateStreamWithConfig", 0);
    static int fake_stream;
    if (stream) { *stream = &fake_stream; }
    return 0;
}

ACL_API int aclrtPointerGetAttributes(const void *ptr, void *attributes) {
    (void)ptr;
    mock_record("aclrtPointerGetAttributes", 0);
    if (!attributes) { return 160000; }   /* ACL_ERROR_INVALID_PARAM */
    unsigned int *loc = (unsigned int *)attributes;
    const char *fake = getenv("MOCK_ASCEND_FAKE_NPU");
    int dev = (fake && strcmp(fake, "1") == 0) ? 1 : 0;   /* DEVICE=1 / HOST=0 */
    loc[0] = 0;      /* location.id */
    loc[1] = (unsigned int)dev;   /* location.type */
    loc[2] = 4096;   /* pageSize */
    loc[3] = 0;      /* rsv[4] */
    loc[4] = 0;
    loc[5] = 0;
    loc[6] = 0;
    return 0;   /* ACL_SUCCESS */
}

/* ============================================================================
 * ★F21（batch3 2026-10-24）：真实 AscendDirectTransport 的 ContextManager:mobile
 *   （context_manager.cpp:55-120）调用面 —— aclrtSetDevice /
 *   aclrtGetPhyDevIdByLogicDevId（fake libascendcl 此前缺，引擎启动时序必调）。
 * mock 语义：单逻辑 NPU（count=1）+ logic→physical 1:1（identity）。
 * 真签名：aclError aclrtSetDevice(int32_t deviceId)
 *          aclError aclrtGetPhyDevIdByLogicDevId(int32_t logicId, int32_t *physicalId)
 * ==========================================================================*/
ACL_API int aclrtSetDevice(int32_t deviceId) {
    (void)deviceId;
    mock_record("aclrtSetDevice", 0);
    return 0;   /* ACL_SUCCESS（单逻辑 NPU no-op） */
}

ACL_API int aclrtGetPhyDevIdByLogicDevId(int32_t logicId, int32_t *physicalId) {
    (void)logicId;
    mock_record("aclrtGetPhyDevIdByLogicDevId", 0);
    if (physicalId) { *physicalId = 0; }   /* 1:1 identity，单 NPU */
    return 0;   /* ACL_SUCCESS */
}

/* ============================================================================
 * ★F22（batch3 2026-10-24）：真实 ascend_allocator.cpp（fabric + host 双路径）
 * 的 acl 分配桩。fake 语义 = "设备虚拟地址本地化"：MallocPhysical/
 * ReserveMemAddress 返回 host malloc（进程内有效；跨进程同址由 metadata 的
 * local/remote 地址交换保证，fake adxl 传输按对端地址 memcpy）；
 * Map/Unmap/Release/Free 全 no-op 成功。host 路径 aclrtMallocHost 同理。
 * ==========================================================================*/
ACL_API int aclrtMallocPhysical(void **handle, uint64_t size, void *prop,
                                uint64_t flags) {
    (void)prop;
    (void)flags;
    mock_record("aclrtMallocPhysical", size);
    if (handle) { *handle = malloc((size_t)(size ? size : 1)); }
    return 0;
}

ACL_API int aclrtReserveMemAddress(void **va, uint64_t size, uint64_t alignment,
                                   void *startAddr, uint64_t flags) {
    (void)alignment;
    (void)startAddr;
    (void)flags;
    mock_record("aclrtReserveMemAddress", size);
    if (va) { *va = malloc((size_t)(size ? size : 1)); }
    return 0;
}

ACL_API int aclrtMapMem(void *va, uint64_t size, size_t offset, void *handle,
                        uint64_t flags) {
    (void)va;
    (void)size;
    (void)offset;
    (void)handle;
    (void)flags;
    mock_record("aclrtMapMem", 0);
    return 0;
}

ACL_API int aclrtUnmapMem(void *va) {
    (void)va;
    mock_record("aclrtUnmapMem", 0);
    return 0;
}

ACL_API int aclrtReleaseMemAddress(void *va) {
    (void)va;
    mock_record("aclrtReleaseMemAddress", 0);
    return 0;
}

ACL_API int aclrtFreePhysical(void *handle) {
    (void)handle;
    mock_record("aclrtFreePhysical", 0);
    return 0;
}

ACL_API int aclrtMallocHost(void **buf, uint64_t size) {
    mock_record("aclrtMallocHost", size);
    if (buf) { *buf = malloc((size_t)(size ? size : 1)); }
    return 0;
}

ACL_API int aclrtFreeHost(void *buf) {
    (void)buf;
    mock_record("aclrtFreeHost", 0);
    return 0;
}

ACL_API int aclrtDestroyStream(void *stream) {
    (void)stream;
    mock_record("aclrtDestroyStream", 0);
    return 0;
}

ACL_API int aclrtMemcpy(void *dst, uint64_t destMax, const void *src,
                        uint64_t count, uint32_t kind) {
    (void)destMax;
    (void)kind;
    mock_record("aclrtMemcpy", count);
    if (count > 0 && dst && src) { memcpy(dst, src, (size_t)count); }
    return 0;
}

/* local_copy_engine.cpp:255 同步批量拷贝（9 参，同 aclrtMemcpyBatchAsync 减 stream） */
ACL_API int aclrtMemcpyBatch(void **dsts, size_t *destMaxs, void **srcs,
                             size_t *sizes, size_t numBatches, void *attrs,
                             size_t *attrsIndexes, size_t numAttrs,
                             size_t *failIndex) {
    (void)destMaxs;
    (void)attrs;
    (void)attrsIndexes;
    (void)numAttrs;
    size_t total = 0;
    for (size_t i = 0; i < numBatches; i++) {
        size_t sz = (sizes != NULL) ? sizes[i] : 0;
        total += (uint64_t)sz;
        if (sz > 0 && dsts && srcs && dsts[i] && srcs[i]) {
            memcpy(dsts[i], srcs[i], sz);
        }
    }
    mock_record("aclrtMemcpyBatch", (uint64_t)total);
    if (failIndex) { *failIndex = numBatches; }
    return 0;
}

/* local_copy_engine.cpp:352/360：stream 同步等待/中止（fake no-op 恒 0） */
ACL_API int aclrtSynchronizeStreamWithTimeout(void *stream, int32_t timeout) {
    (void)stream;
    (void)timeout;
    mock_record("aclrtSynchronizeStreamWithTimeout", 0);
    return 0;
}

ACL_API int aclrtStreamAbort(void *stream) {
    (void)stream;
    mock_record("aclrtStreamAbort", 0);
    return 0;
}

/* ============================================================================
 * ★F23（batch3 2026-10-24）：libtransfer_engine.so / ascend_transport.so 的
 * undefined 全集收敛（nm 枚举 36 符号，比对后补齐 8 个）—— fabric 共享内存
 * 导入/访问控制 + host 注册 + SoC 名 + 设备映射。all no-op 恒 0 兜底。
 * ==========================================================================*/
ACL_API int aclrtCreateStream(void **stream) {
    mock_record("aclrtCreateStream", 0);
    static int fake_stream;
    if (stream) { *stream = &fake_stream; }
    return 0;
}

ACL_API int aclrtMemImportFromShareableHandleV2(const void *handle,
                                                int32_t flag, void **device_ptr) {
    (void)flag;
    mock_record("aclrtMemImportFromShareableHandleV2", 0);
    if (device_ptr) { *device_ptr = (void *)handle; }   /* 本机同址语义 */
    return 0;
}

ACL_API int aclrtMemSetAccess(const void *descriptors, uint64_t count) {
    (void)descriptors;
    (void)count;
    mock_record("aclrtMemSetAccess", 0);
    return 0;
}

ACL_API int aclrtMemGetAllocationGranularity(const void *prop, size_t *granularity) {
    (void)prop;
    mock_record("aclrtMemGetAllocationGranularity", 0);
    if (granularity) { *granularity = 4096; }   /* 页对齐典型值 */
    return 0;
}

ACL_API int aclrtHostRegister(void *ptr, uint64_t size, void *reserved) {
    (void)ptr;
    (void)size;
    (void)reserved;
    mock_record("aclrtHostRegister", size);
    return 0;
}

ACL_API int aclrtHostUnregister(void *ptr) {
    (void)ptr;
    mock_record("aclrtHostUnregister", 0);
    return 0;
}

ACL_API int aclrtGetSocName(const char **name) {
    mock_record("aclrtGetSocName", 0);
    if (name) {
        const char *env_soc = getenv("MOCK_SOC_VERSION");
        if (env_soc && env_soc[0] != '\0') {
            if (strcmp(env_soc, "910c") == 0 || strcmp(env_soc, "910C") == 0 ||
                strcmp(env_soc, "a3") == 0 || strcmp(env_soc, "A3") == 0) {
                *name = "Ascend910_9391";
            } else if (strncmp(env_soc, "Ascend", 6) == 0) {
                *name = env_soc;
            } else {
                *name = "Ascend910B4";
            }
        } else {
            *name = "Ascend910B4";
        }
    }
    return 0;
}

ACL_API int aclrtGetLogicDevIdByUserDevId(int32_t user_dev_id, int32_t *logic_dev_id) {
    (void)user_dev_id;
    mock_record("aclrtGetLogicDevIdByUserDevId", 0);
    if (logic_dev_id) { *logic_dev_id = 0; }   /* 单 NPU identity */
    return 0;
}
