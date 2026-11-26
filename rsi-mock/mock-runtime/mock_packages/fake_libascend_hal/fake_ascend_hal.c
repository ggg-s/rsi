/* 假 libascend_hal.so（B16，2026-10-10 v0.30 适配）。

## 为什么需要（v0.30 容器内 segfault 实测 + LD_DEBUG=libs 追踪）

v0.30 主线 E2E 里，P/D worker 在 `mooncake_hybrid_connector.register_kv_caches`
之后（首次建 `KVCacheSendingThread`）**硬崩**：

    Inconsistency detected by ld.so: dl-tls.c: 618:
        _dl_allocate_tls_init: Assertion `listp != NULL' failed!

`LD_DEBUG=libs` 追踪崩溃 worker 的**最后活动**显示：动态链接器在 dlopen **真实 CANN
库链**（`libascend_trace.so` 等）时，`libascend_trace.so` 引用的 **`drv*`/`hal*` HAL
符号**（`drvHdcGetCapacity` 等 25 个）**未定义**（它们本应由真 `libascend_hal.so`
提供，而该库只存在于 devlib/，不在搜索路径）⟹ **符号查找 fatal ⟹ dlopen 失败 ⟹
glibc 回滚（dlclose-like）半加载的库 ⟹ TLS slotinfo 作废 ⟹ 下一次 `pthread_create`
触发 `dl-tls.c:618` 断言**（与 B11 同款机制；B11 元凶是镜像 v0.23
`vllm_ascend_C...so`，本处是 CANN trace/HAL 链）。

★ 为什么 v0.23 不崩、v0.30 崩：v0.30 的 KV 初始化时序使该 CANN 链的 dlopen 落在
**线程已存在之后**，从而踩中 glibc 的 dlopen × TLS 病理；v0.23 时序不同未踩中。

## 语义

本库是**纯依赖占位**（stub）：导出 CANN 库实际引用的 HAL 门面符号（`drv*`/`hal*`，
返回 0 / 空操作），让动态链接的**符号解析成功** ⟹ dlopen 成功 ⟹ **不回滚** ⟹ TLS
不再损坏。mock 环境**不真调驱动层**（不挂 `/dev/davinci*`，对齐 SR4/SR5），故这些
符号**永不被真实调用**；即便被调，空实现返回成功即可（对齐 SR7 mock 语义）。

## 符号清单来源

`nm -D --undefined-only /usr/local/Ascend/cann-9.1.0/lib64/libascend_trace.so |
grep -E '^drv|^hal'`（25 个，见下方 `MOCK_HAL_STUB` 实例化）。若后续 log 显示其他
CANN 库还有未定义符号（`symbol lookup error: undefined symbol: ...`），按同法在本文件
**追加**（保持"只补缺口，不臆造"原则）。
*/

#include <stdint.h>

#define ASCEND_HAL_API __attribute__((visibility("default")))

/* 统一空实现：返回 0（DRV_ERROR_NONE / 成功）。
 * 真签名各异，mock 用最宽签名 + 恒返 0（对齐其他 fake 库的 MOCK 语义），
 * aarch64 AAPCS64 形参溢出仅压栈、不被读取，无越界风险。 */
#define MOCK_HAL_STUB(name) \
    ASCEND_HAL_API int name(void *a, void *b, void *c, void *d, void *e, \
                            void *f, void *g, void *h, void *i, void *j) { \
        (void)a; (void)b; (void)c; (void)d; (void)e; \
        (void)f; (void)g; (void)h; (void)i; (void)j; \
        return 0; \
    }

/* —— libascend_trace.so 引用的 HAL 门面符号（25 个）—— */
MOCK_HAL_STUB(drvDeviceGetIndexByPhyId)
MOCK_HAL_STUB(drvDeviceGetPhyIdByIndex)
MOCK_HAL_STUB(drvGetDevIDs)
MOCK_HAL_STUB(drvGetDevNum)
MOCK_HAL_STUB(drvHdcAddMsgBuffer)
MOCK_HAL_STUB(drvHdcAllocMsg)
MOCK_HAL_STUB(drvHdcClientCreate)
MOCK_HAL_STUB(drvHdcClientDestroy)
MOCK_HAL_STUB(drvHdcEpollClose)
MOCK_HAL_STUB(drvHdcEpollCreate)
MOCK_HAL_STUB(drvHdcEpollCtl)
MOCK_HAL_STUB(drvHdcEpollWait)
MOCK_HAL_STUB(drvHdcFreeMsg)
MOCK_HAL_STUB(drvHdcGetCapacity)
MOCK_HAL_STUB(drvHdcGetMsgBuffer)
MOCK_HAL_STUB(drvHdcReuseMsg)
MOCK_HAL_STUB(drvHdcSendFile)
MOCK_HAL_STUB(drvHdcServerCreate)
MOCK_HAL_STUB(drvHdcServerDestroy)
MOCK_HAL_STUB(drvHdcSessionAccept)
MOCK_HAL_STUB(drvHdcSessionClose)
MOCK_HAL_STUB(drvHdcSessionConnect)
MOCK_HAL_STUB(drvHdcSetSessionReference)
MOCK_HAL_STUB(halHdcGetSessionAttr)
MOCK_HAL_STUB(halHdcRecv)
MOCK_HAL_STUB(halHdcSend)
MOCK_HAL_STUB(halHdcSessionConnectEx)
MOCK_HAL_STUB(halHostUnregister)

/* —— libruntime.so 引用的符号（6 个，P 侧 offload 路径会 dlopen 真 libruntime.so）—— */
MOCK_HAL_STUB(drv_log_report_err_msg_handle_register)
MOCK_HAL_STUB(drv_log_report_err_msg_handle_unregister)
MOCK_HAL_STUB(halGetDeviceInfo)
MOCK_HAL_STUB(halGetSocVersion)
MOCK_HAL_STUB(halMapErrorCode)
