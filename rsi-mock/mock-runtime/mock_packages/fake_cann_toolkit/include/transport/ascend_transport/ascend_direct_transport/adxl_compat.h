// 修正版 adxl_compat.h（batch3 fake libllm_datadist.so 编译专用）。
//
// 以 mooncake 仓真文件（mooncake-transfer-engine/include/transport/
// ascend_transport/ascend_direct_transport/adxl_compat.h）为基底，仅一处
// 差异：`class AdxlEngineImpl;` 由 AdxlEngine 的嵌套前向声明移到 namespace
// adxl 顶层 —— 使 fake libllm_datadist.so 能在库外定义 AdxlEngineImpl。
//
// ABI 自洽性说明：AdxlEngineImpl 只被 AdxlEngine 内部（unique_ptr 成员、
// 构造/析构）使用，从不跨编译单元被 mooncake engine.so 引用；故它与真
// 嵌套声明的 mangle 差异只发生在 fake 库内部，对上层零影响。
#ifndef MOCK_ADXL_COMPAT_H
#define MOCK_ADXL_COMPAT_H

#include <graph/ascend_string.h>

#include <acl/acl.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#ifdef FUNC_VISIBILITY
#define ASCEND_FUNC_VISIBILITY __attribute__((visibility("default")))
#else
#define ASCEND_FUNC_VISIBILITY
#endif

namespace adxl {

class AdxlEngineImpl;  // ← batch3 修正：顶层前向声明（原为 AdxlEngine 嵌套成员）

using Status = uint32_t;
using AscendString = ge::AscendString;
using TransferReq = void*;
using MemHandle = void*;

constexpr Status SUCCESS = 0U;
constexpr Status PARAM_INVALID = 103900U;
constexpr Status TIMEOUT = 103901U;
constexpr Status NOT_CONNECTED = 103902U;
constexpr Status ALREADY_CONNECTED = 103903U;
constexpr Status NOTIFY_FAILED = 103904U;
constexpr Status UNSUPPORTED = 103905U;
constexpr Status FAILED = 503900U;
constexpr Status RESOURCE_EXHAUSTED = 203900U;

enum MemType { MEM_DEVICE, MEM_HOST };

enum TransferOp { READ, WRITE };

struct MemDesc {
    uintptr_t addr;
    size_t len;
    uint8_t reserved[128] = {};
};

struct TransferOpDesc {
    uintptr_t local_addr;
    uintptr_t remote_addr;
    size_t len;
};

enum class TransferStatus { WAITING, COMPLETED, TIMEOUT, FAILED };

struct TransferArgs {
    uint8_t reserved[128] = {};
};

enum FeatureType : int32_t {
    AUTO_CONNECT = 0,
    CLIENT_SERVER_COMM = 1,
};

using ShareableHandle = aclrtMemFabricHandle;

class ASCEND_FUNC_VISIBILITY AdxlEngine {
   public:
    AdxlEngine();
    ~AdxlEngine();

    Status Initialize(const AscendString& local_engine,
                      const std::map<AscendString, AscendString>& options);

    void Finalize();

    Status RegisterMem(const MemDesc& mem, MemType type, MemHandle& mem_handle);

    Status DeregisterMem(MemHandle mem_handle);

    Status Connect(const AscendString& remote_engine,
                   int32_t timeout_in_millis = 1000);

    Status Disconnect(const AscendString& remote_engine,
                      int32_t timeout_in_millis = 1000);

    Status TransferSync(const AscendString& remote_engine, TransferOp operation,
                        const std::vector<TransferOpDesc>& op_descs,
                        int32_t timeout_in_millis = 1000);

    __attribute__((weak)) Status
    TransferAsync(const AscendString& remote_engine, TransferOp operation,
                  const std::vector<TransferOpDesc>& op_descs,
                  const TransferArgs& optional_args, TransferReq& req);

    __attribute__((weak)) Status GetTransferStatus(const TransferReq& req,
                                                   TransferStatus& status);

    __attribute__((weak)) static Status MallocMem(MemType type, size_t size,
                                                  void** ptr);

    __attribute__((weak)) static Status ExportToShareableHandle(
        void* addr, ShareableHandle& handle);

    __attribute__((weak)) static Status FreeMem(void* ptr);

    __attribute__((weak)) static Status GetCapability(FeatureType feature_type,
                                                      int32_t& value);

   private:
    std::unique_ptr<AdxlEngineImpl> impl_;
};

inline bool IsAdxlFeatureSupported(FeatureType feature) {
    if (&AdxlEngine::GetCapability == nullptr) {
        return false;
    }
    int32_t val = 0;
    const Status st = AdxlEngine::GetCapability(feature, val);
    return st == SUCCESS && val == 1;
}
}  // namespace adxl

#endif  // MOCK_ADXL_COMPAT_H
