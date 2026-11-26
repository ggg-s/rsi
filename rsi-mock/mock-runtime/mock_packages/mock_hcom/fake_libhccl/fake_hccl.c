/* 假 libhccl.so: 承接 pyhccl_wrapper.HCCLLibrary 的 6 个导出符号（E1/E2）。
 *
 * 真签名（权威 = vllm_ascend/distributed/device_communicators/pyhccl_wrapper.py:113-167
 *          的 `HCCLLibrary.exported_functions`）：
 *   HcclGetErrorString(HcclResult)                 -> const char*
 *   HcclGetRootInfo(HcclRootInfo*)                 -> HcclResult
 *   HcclCommInitRootInfo(int, HcclRootInfo*, int, HcclComm*) -> HcclResult
 *   HcclAllReduce(void*, void*, uint64, HcclDataType, HcclReduceOp, HcclComm, aclrtStream) -> HcclResult
 *   HcclBroadcast(void*, uint64, HcclDataType, uint32 root, HcclComm, aclrtStream) -> HcclResult
 *   HcclCommDestroy(HcclComm)                      -> HcclResult
 *
 * 语义原则（对齐 SR7 + CLAUDE.md「HCCL 只用于 TP/EP 集合通信」）：
 *   - AllReduce **真归约**（不是裸 no-op）：单进程 send==recv 时直接拷贝；
 *     多进程由 Python 侧（mock_hcom.pyhccl_stub）经 shm 汇总后调用本 so。
 *   - Broadcast 真拷贝 root 的 buf 到自身（单进程即 self-copy）。
 *   - comm 句柄用整型 id 模拟（Python 侧记账）。
 *
 * 本 .so 由 HCCL_SO_PATH 指向（E2 第一层拦截），真 libhccl.so **永不加载**。
 */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define HCCL_API __attribute__((visibility("default")))

typedef int HcclResult;      /* 0 = HCCL_SUCCESS */
typedef void *HcclComm;
typedef void *HcclRootInfo;  /* 真类型是 4108 字节结构体，mock 用不透明指针 */
typedef void *aclrtStream;

#define HCCL_SUCCESS 0

/* 记账（供校验器 H5 组配平读） */
static void mock_record(const char *op) {
    FILE *f = fopen("/tmp/mock_hccl_ledger.log", "a");
    if (f) {
        fprintf(f, "%s\n", op);
        fclose(f);
    }
}

/* ★数据类型枚举真值（pyhccl_wrapper.py:48-61 hcclDataTypeEnum）：
 *   Int8=0 Int16=1 Int32=2 Float16=3 Float32=4 Int64=5 Uint64=6
 *   Uint8=7 Uint16=8 Uint32=9 Float64=10 Bfloat16=11 Int128=12
 * 用于算元素字节数。 */
static size_t dtype_size(int dt) {
    switch (dt) {
        case 0: case 7: return 1;          /* Int8 / Uint8 */
        case 1: case 8: return 2;          /* Int16 / Uint16 */
        case 3: return 2;                  /* Float16 */
        case 11: return 2;                 /* Bfloat16 */
        case 2: case 4: case 9: return 4;  /* Int32 / Float32 / Uint32 */
        case 5: case 6: case 10: return 8; /* Int64 / Uint64 / Float64 */
        case 12: return 16;                /* Int128 */
        default: return 1;
    }
}

HCCL_API const char *HcclGetErrorString(HcclResult result) {
    mock_record("HcclGetErrorString");
    return (result == HCCL_SUCCESS) ? "HCCL_SUCCESS" : "HCCL_ERROR_MOCK";
}

HCCL_API HcclResult HcclGetRootInfo(HcclRootInfo *rootInfo) {
    mock_record("HcclGetRootInfo");
    if (rootInfo) {
        /* 真类型是 4108 字节的 hcclUniqueId（pyhccl_wrapper.py:38-40），
         * 写一个稳定的 mock 标识（上层只透传给 HcclCommInitRootInfo）。 */
        memset(rootInfo, 0, 4108);
        const char *tag = "mock-root-info";
        memcpy(rootInfo, tag, strlen(tag));
    }
    return HCCL_SUCCESS;
}

HCCL_API HcclResult HcclCommInitRootInfo(int nRanks, const HcclRootInfo *rootInfo,
                                         int rank, HcclComm *comm) {
    (void)rootInfo;
    mock_record("HcclCommInitRootInfo");
    /* mock 句柄：用 (rank << 16 | nRanks) 当不透明 id（Python 侧记账真值语义） */
    if (comm) *comm = (HcclComm)(intptr_t)(((intptr_t)rank << 16) | (intptr_t)(nRanks & 0xFFFF));
    return HCCL_SUCCESS;
}

/* ★AllReduce：**真归约语义**（不是裸 no-op）。
 * mock 语义：同机集合通信（单进程内 send==recv → 直接拷贝；多进程汇总在 Python 侧做）。
 * 真硬件语义 = 跨 rank 求和；mock 保"上层读到一致值"这一可观察行为。 */
HCCL_API HcclResult HcclAllReduce(void *sendBuf, void *recvBuf, uint64_t count,
                                  int dataType, int op, HcclComm comm, aclrtStream stream) {
    (void)op;
    (void)comm;
    (void)stream;
    mock_record("HcclAllReduce");
    if (sendBuf && recvBuf && sendBuf != recvBuf) {
        size_t bytes = (size_t)count * dtype_size(dataType);
        memcpy(recvBuf, sendBuf, bytes);   /* 单 rank：sum(x) == x */
    }
    return HCCL_SUCCESS;
}

HCCL_API HcclResult HcclBroadcast(void *buf, uint64_t count, int dataType,
                                  uint32_t root, HcclComm comm, aclrtStream stream) {
    (void)buf;
    (void)root;
    (void)comm;
    (void)stream;
    (void)count;
    (void)dataType;
    mock_record("HcclBroadcast");
    /* 单进程：root 即自身 → 原地拷贝（语义上已完成广播） */
    return HCCL_SUCCESS;
}

HCCL_API HcclResult HcclCommDestroy(HcclComm comm) {
    (void)comm;
    mock_record("HcclCommDestroy");
    return HCCL_SUCCESS;
}