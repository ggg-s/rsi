/* 假 libacl_rt.so（D2）：承接 camem 的 device_allocator 下沉（aclrtMalloc/Free）。
 *
 * 背景（doc 33 §3.2 G2 + doc 34 §3.1）：``camem`` 的 device_allocator 下沉 C++ 层；
 * ``camem.czz`` 会读 ``/proc/self/maps`` 判断 NPU 地址 → mock 需假 ``libacl_rt.so``
 * 承接 ``aclrtMalloc`` / ``aclrtFree``。
 *
 * ★真签名（权威 = huawei_runtime_ref/.../acl_rt.h）：
 *   aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy);
 *   aclError aclrtFree(void *devPtr);
 *   aclError aclrtMallocAlign32(void **devPtr, size_t size, aclrtMemMallocPolicy policy);
 *   aclError aclrtGetMemInfo(aclrtMemAttr attr, size_t *freeSize, size_t *totalSize);
 *
 * 语义：mock 从 host heap 取块冒充 device 内存；水位记账对齐 mock 显存配置。
 */

#define _POSIX_C_SOURCE 200112L   /* posix_memalign 需此宏，必须先于任何 #include */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ACL_API __attribute__((visibility("default")))

#define ACL_SUCCESS 0
#define ACL_ERROR_FAILURE 1

/* 记账（对齐 A3 的 /tmp/mock_acl_ledger.log） */
static void mock_record(const char *op, uint64_t bytes) {
    FILE *f = fopen("/tmp/mock_acl_ledger.log", "a");
    if (f) {
        fprintf(f, "%s %llu\n", op, (unsigned long long)bytes);
        fclose(f);
    }
}

/* 默认水位 64GB（由 MOCK_NPU_MEM_GB 覆盖；camem 读它判"设备容量"） */
static uint64_t mock_watermark_bytes(void) {
    const char *env = getenv("MOCK_NPU_MEM_GB");
    double gb = env ? atof(env) : 64.0;
    if (gb <= 0.0) gb = 64.0;
    return (uint64_t)(gb * 1024.0 * 1024.0 * 1024.0);
}

/* --- 已分配指针登记表（防双释放 abort）---
 * 容量 4096 项，线性查找；mock 场景分配次数少，够用。
 * 线程安全：mock 单线程使用，不做加锁（真场景多线程需换 mutex）。 */
#define MOCK_PTR_MAX 4096
static void *g_live_ptrs[MOCK_PTR_MAX];
static size_t g_live_n = 0;

static int mock_track(void *p) {
    if (!p) return 0;
    if (g_live_n >= MOCK_PTR_MAX) return 0;   /* 表满：退化为不登记 */
    g_live_ptrs[g_live_n++] = p;
    return 1;
}

static int mock_untrack(void *p) {
    for (size_t i = 0; i < g_live_n; i++) {
        if (g_live_ptrs[i] == p) {
            g_live_ptrs[i] = g_live_ptrs[--g_live_n];
            return 1;   /* 在册，可安全释放 */
        }
    }
    return 0;           /* 不在册 = 重复释放 / 野指针 → 挡住 */
}

ACL_API int aclrtMalloc(void **devPtr, size_t size, int policy) {
    (void)policy;
    mock_record("aclrtMalloc", (uint64_t)size);
    if (!devPtr) return ACL_ERROR_FAILURE;
    /* mock：host malloc 冒充 device 内存（默认假分配，不占 HBM） */
    *devPtr = malloc(size ? size : 1);
    if (!*devPtr) return ACL_ERROR_FAILURE;
    mock_track(*devPtr);
    return ACL_SUCCESS;
}

ACL_API int aclrtFree(void *devPtr) {
    mock_record("aclrtFree", 0);
    if (!devPtr) return ACL_SUCCESS;   /* 真 aclrtFree(NULL) 返回成功 */
    /* ★防双释放：glibc free() 对已知块二次释放会 abort（tcache double free），
     *   直接杀死 mock 进程。真 aclrtFree 对非法指针返回错误码而非 abort，
     *   故此处用地址登记表挡住重复/NULL 释放，返回 ACL_ERROR_FAILURE。 */
    if (!mock_untrack(devPtr)) return ACL_ERROR_FAILURE;
    free(devPtr);
    return ACL_SUCCESS;
}

/* ★aclrtMallocAlign32 契约：返回地址必须 32 字节对齐（名字即契约）。
 *   glibc malloc 只保证 16 字节（x86_64），故用 posix_memalign 重实现；
 *   并记录原始 malloc 指针以便 aclrtFree 正确处理（两者可互 free）。 */
ACL_API int aclrtMallocAlign32(void **devPtr, size_t size, int policy) {
    (void)policy;
    mock_record("aclrtMallocAlign32", (uint64_t)size);
    if (!devPtr) return ACL_ERROR_FAILURE;
    void *p = NULL;
    if (posix_memalign(&p, 32, size ? size : 1) != 0) return ACL_ERROR_FAILURE;
    *devPtr = p;
    if (!p) return ACL_ERROR_FAILURE;
    mock_track(p);   /* 与 aclrtMalloc 共享登记表，使 aclrtFree 可正确释放 */
    return ACL_SUCCESS;
}

/* acldrtMemAttr 枚举：0 = ACL_MEM_TYPE_HIGH_BAND_WIDTH，1 = ACL_MEM_TYPE_LOW_BAND_WIDTH */
ACL_API int aclrtGetMemInfo(int attr, size_t *freeSize, size_t *totalSize) {
    (void)attr;
    mock_record("aclrtGetMemInfo", 0);
    uint64_t wm = mock_watermark_bytes();
    if (freeSize) *freeSize = (size_t)wm;
    if (totalSize) *totalSize = (size_t)wm;
    return ACL_SUCCESS;
}