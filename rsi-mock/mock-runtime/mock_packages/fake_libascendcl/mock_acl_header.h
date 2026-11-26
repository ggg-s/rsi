/* 假 libascendcl.so 承接的 5 个符号签名声明（doc 34 §1.4）。
 *
 * 仅供 build.sh 编译与调用方对照；真实调用方是 vllm_ascend_C.so
 * （由 LD_LIBRARY_PATH 遮蔽后 dlopen 到本 .so）。
 */

#ifndef MOCK_ACL_HEADER_H
#define MOCK_ACL_HEADER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ACL_SUCCESS 0

int aclrtMemcpyAsync(void *dst, uint64_t destMax, const void *src,
                     uint64_t count, uint32_t kind, void *stream);

/* 真签名 10 参（acl_rt.h:4269）；attrs 为 aclrtMemcpyBatchAttr*，
 * 此处以 void* 承接（mock 忽略其内容）。 */
int aclrtMemcpyBatchAsync(void **dsts, size_t *destMaxs, void **srcs,
                          size_t *sizes, size_t numBatches, void *attrs,
                          size_t *attrsIndexes, size_t numAttrs,
                          size_t *failIndex, void *stream);

/* ★符号名无 rt 前缀（调用点 torch_binding.cpp:400）；3 参，返回 int64_t* */
int aclGetDeviceCapability(uint32_t deviceId, int32_t deviceInfo, int64_t *value);

int aclrtGetDeviceInfo(uint32_t deviceId, int32_t attr, int64_t *value);

int aclrtHostGetDevicePointer(void **pDevice, void *pHost, uint32_t flag);

int aclrtGetDevice(int32_t *deviceId);

int aclrtLaunchHostFunc(void *stream, void (*fn)(void *), void *arg);

#ifdef __cplusplus
}
#endif

#endif /* MOCK_ACL_HEADER_H */