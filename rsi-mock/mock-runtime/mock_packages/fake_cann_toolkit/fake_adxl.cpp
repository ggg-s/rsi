/**
 * fake_adxl.cpp — batch3 假 libllm_datadist.so：真实 mooncake AscendDirectTransport
 * 的 ADXL（LLM data distributor）假实现
 *
 * 目的（主人 id:t18i16：把纯硬件行为伪装，其余尽可能贴 C48-SMG 真实）：
 *   AscendDirectTransport 的软件控制流（connect 管理 / TransferAsync 发起 /
 *   GetTransferStatus 轮询 / WAITING→COMPLETED 状态机 / 超时 disconnect /
 *   batch req_handle 轮询、failAllPendingOnRoute 路由级失败 / slice 批处理）
 *   全部真实执行（真源码在容器树 src/transport/ascend_transport/ 下）；
 *   仅把 ADXL/片上网口物理触达（网卡收发包、RoCE、HCCS 直连）替换为：
 *     - TCP loopback 真字节搬运（同机 P/D 跨进程，对端 handler 把 payload
 *       写进对端 remote_addr —— 真传输的地址交换经 metadata 完成，对端
 *       虚地址在对端进程内有效）
 *     - 异步语义真实保留（TransferAsync 提交 → WAITING → I/O 线程完成 →
 *       COMPLETED），GetTransferStatus 轮询真正阻塞等待
 *
 * ABI：mangle 与真 libllm_datadist.so 一致（adxl::AdxlEngine，声明头 =
 * 本目录 include/transport/ascend_transport/ascend_direct_transport/
 * adxl_compat.h —— 真文件副本，仅把 AdxlEngineImpl 前向声明移到顶层，
 * 使 fake 能在库外定义 impl 类），编译为同 SONAME 的 libllm_datadist.so，
 * 经 LD_LIBRARY_PATH 前置替换。
 */
#include "transport/ascend_transport/ascend_direct_transport/adxl_compat.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace adxl {
namespace {

// 帧大小 = sizeof(FrameHeader) = 32（尾部 4B padding）。
// ★实测坑（2026-10-24）：曾写死 28 ⟹ 只搬 op+seq+len+addr 低 4B，
//   addr 高 4B 读未初始化栈污 ⟹ D 发 0x0000fffd46208000、P 收到 0x46208000
//   ⟹ handler memcpy 无效地址 SIGSEGV ⟹ 对端 EPIPE。
constexpr int kFrameSize = 32;

struct FrameHeader {
  uint32_t op;  // 0=READ 1=WRITE
  uint64_t seq;
  uint64_t len;
  uint64_t addr;
};

std::string Hex(const void *p, size_t n) {
  const unsigned char *b = (const unsigned char *)p;
  std::string s;
  char tmp[8];
  for (size_t i = 0; i < n; i++) {
    snprintf(tmp, sizeof(tmp), "%02x", b[i]);
    s += tmp;
  }
  return s;
}

std::string GetUs() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  char buf[64];
  snprintf(buf, sizeof(buf), "%ld.%06ld", (long)tv.tv_sec, (long)tv.tv_usec);
  return std::string(buf);
}

void Log(const std::string &msg) {
  fprintf(stderr, "[MOCK-ADXL] %s %s\n", GetUs().c_str(), msg.c_str());
}

bool ParseEngine(const std::string &name, std::string &host, int &port) {
  size_t c = name.rfind(':');
  if (c != std::string::npos && name.find(':') == c) {  // 恰好一个冒号
    host = name.substr(0, c);
    port = atoi(name.substr(c + 1).c_str());
    return !host.empty() && port > 0;
  }
  host = name;
  port = 32768;
  return !host.empty();
}

bool SendAll(int fd, const void *buf, size_t n) {
  const char *p = (const char *)buf;
  size_t off = 0;
  while (off < n) {
    ssize_t w = send(fd, p + off, n - off, MSG_NOSIGNAL);
    if (w <= 0) return false;
    off += (size_t)w;
  }
  return true;
}

bool RecvExact(int fd, void *buf, size_t n) {
  char *p = (char *)buf;
  size_t off = 0;
  while (off < n) {
    ssize_t r = recv(fd, p + off, n - off, 0);
    if (r <= 0) return false;
    off += (size_t)r;
  }
  return true;
}

int TcpConnect(const std::string &name) {
  std::string host;
  int port = 0;
  if (!ParseEngine(name, host, port)) {
    Log("TcpConnect invalid engine name=" + name);
    return -1;
  }
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo *res = nullptr;
  char portstr[16];
  snprintf(portstr, sizeof(portstr), "%d", port);
  if (getaddrinfo(host.c_str(), portstr, &hints, &res) != 0) {
    Log("TcpConnect getaddrinfo FAILED name=" + name);
    return -1;
  }
  int fd = -1;
  int last_errno = 0;
  for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
    fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) continue;
    if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
    last_errno = errno;
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0) {
    Log("TcpConnect connect FAILED name=" + name + " errno=" +
        std::to_string(last_errno));
  }
  if (fd >= 0) {
    struct timeval tv;
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
  return fd;
}

struct Task {
  uint64_t seq = 0;
  std::string remote;
  TransferOp op = READ;
  int total = 0;
  int done = 0;
  int failed = 0;
  bool finished = false;
  TransferStatus status = TransferStatus::WAITING;
};

struct MemReg {
  uintptr_t addr;
  size_t len;
  MemType type;
};

/* MallocMem 分配集（进程级：MallocMem/ExportToShareableHandle/FreeMem 均为
 * static，无 impl_ 成员可挂，放匿名命名空间由本 TU 内部访问） */
std::mutex g_heap_mu;
std::map<void *, size_t> g_heap;

}  // namespace

class AdxlEngineImpl {
 public:
  std::string local_name_;
  std::string local_host_;
  int local_port_ = 0;
  int listen_fd_ = -1;
  bool running_ = false;
  std::thread accept_thread_;

  std::mutex conn_mu_;
  std::map<std::string, int> conn_fd_;

  std::mutex task_mu_;
  std::map<uint64_t, std::shared_ptr<Task>> tasks_;
  uint64_t seq_ = 1;

  std::mutex reg_mu_;
  std::vector<MemReg> regs_;

  int GetConn(const std::string &remote) {
    std::lock_guard<std::mutex> lk(conn_mu_);
    auto it = conn_fd_.find(remote);
    if (it != conn_fd_.end() && it->second >= 0) return it->second;
    int fd = TcpConnect(remote);
    if (fd >= 0) conn_fd_[remote] = fd;
    return fd;
  }

  bool HandleOneConnection(int fd) {
    FrameHeader h;
    if (!RecvExact(fd, &h, kFrameSize)) return false;
    Log("HANDLER recv op=" + std::to_string(h.op) + " seq=" +
        std::to_string(h.seq) + " len=" + std::to_string(h.len) +
        " addr=0x" + [h] {
          char tmp[32];
          snprintf(tmp, sizeof(tmp), "%llx",
                   (unsigned long long)h.addr);
          return std::string(tmp);
        }() + " raw=" + Hex(&h, sizeof(h)));
    if (h.op == 1) {  // WRITE: payload → remote_addr
      std::vector<char> payload(h.len);
      if (!RecvExact(fd, payload.data(), h.len)) return false;
      if (h.addr != 0) memcpy((void *)h.addr, payload.data(), h.len);
      uint64_t ack = h.seq;
      return SendAll(fd, &ack, sizeof(ack));
    }
    // READ: remote_addr → payload 回发
    std::vector<char> payload(h.len);
    if (h.addr != 0 && h.len > 0) memcpy(payload.data(), (void *)h.addr, h.len);
    struct {
      uint64_t seq;
      uint64_t len;
    } rp;
    rp.seq = h.seq;
    rp.len = h.len;
    if (!SendAll(fd, &rp, sizeof(rp))) return false;
    return SendAll(fd, payload.data(), payload.size());
  }

  void AcceptLoop() {
    while (running_) {
      struct sockaddr_storage sa;
      socklen_t sl = sizeof(sa);
      int cfd = accept(listen_fd_, (struct sockaddr *)&sa, &sl);
      if (cfd < 0) {
        if (!running_) break;
        continue;
      }
      std::thread([this, cfd]() {
        while (running_ && HandleOneConnection(cfd)) {
        }
        close(cfd);
      }).detach();
    }
  }

  std::shared_ptr<Task> RunTransfer(const std::string &remote, TransferOp op,
                                    const std::vector<TransferOpDesc> &descs) {
    auto task = std::make_shared<Task>();
    task->remote = remote;
    task->op = op;
    task->total = (int)descs.size();
    task->seq = seq_++;
    {
      std::lock_guard<std::mutex> lk(task_mu_);
      tasks_[task->seq] = task;
    }
    std::thread([this, task, remote, op, descs]() {
      int fd = GetConn(remote);
      for (const auto &d : descs) {
        if (d.len == 0) {
          task->done++;
          continue;
        }
        bool ok = false;
        if (fd >= 0) {
          FrameHeader h;
          h.op = (op == WRITE) ? 1 : 0;
          h.seq = (uint64_t)d.local_addr ^ ((uint64_t)d.remote_addr << 1);
          h.seq = (h.seq == 0) ? 1 : h.seq;
          h.len = d.len;
          h.addr = d.remote_addr;
          Log("XFR send op=" + std::to_string((int)op) + " raw=" +
              Hex(&h, sizeof(h)));
          ok = SendAll(fd, &h, kFrameSize);
          if (ok) {
            if (op == WRITE) {
              ok = SendAll(fd, (void *)d.local_addr, d.len) &&
                   RecvExact(fd, &h.seq, sizeof(h.seq));
            } else {
              struct {
                uint64_t seq;
                uint64_t len;
              } rp;
              std::vector<char> payload(d.len);
              ok = RecvExact(fd, &rp, sizeof(rp)) &&
                   RecvExact(fd, payload.data(), rp.len);
              if (ok) memcpy((void *)d.local_addr, payload.data(), rp.len);
            }
          }
        }
        if (ok) {
          task->done++;
        } else {
          task->failed++;
          if (task->failed <= 3) {
            Log("XFR cmd FAILED op=" + std::to_string((int)op) + " idx=" +
                std::to_string(task->done + task->failed) + " len=" +
                std::to_string(d.len) + " laddr=0x" + [d] {
                  char tmp[32];
                  snprintf(tmp, sizeof(tmp), "%llx",
                           (unsigned long long)d.local_addr);
                  return std::string(tmp);
                }() + " raddr=0x" + [d] {
                  char tmp[32];
                  snprintf(tmp, sizeof(tmp), "%llx",
                           (unsigned long long)d.remote_addr);
                  return std::string(tmp);
                }() + " fd=" + std::to_string(fd) +
                " errno=" + std::to_string(errno));
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(task_mu_);
        task->finished = true;
        task->status = (task->failed == 0) ? TransferStatus::COMPLETED
                                           : TransferStatus::FAILED;
      }
      Log("transfer done seq=" + std::to_string(task->seq) + " remote=" +
          remote + " op=" + std::to_string((int)op) + " descs=" +
          std::to_string(descs.size()) + " done=" + std::to_string(task->done) +
          " failed=" + std::to_string(task->failed) + " -> " +
          (task->status == TransferStatus::COMPLETED ? "COMPLETED"
                                                     : "FAILED"));
    }).detach();
    return task;
  }
};

AdxlEngine::AdxlEngine() : impl_(new AdxlEngineImpl) {}

AdxlEngine::~AdxlEngine() { Finalize(); }

Status AdxlEngine::Initialize(
    const AscendString &local_engine,
    const std::map<AscendString, AscendString> &options) {
  std::string name(local_engine.GetString());
  impl_->local_name_ = name;
  ParseEngine(name, impl_->local_host_, impl_->local_port_);
  if (impl_->local_port_ > 0) {
    impl_->listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (impl_->listen_fd_ < 0) return FAILED;
    int on = 1;
    setsockopt(impl_->listen_fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)impl_->local_port_);
    if (bind(impl_->listen_fd_, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        listen(impl_->listen_fd_, 128) != 0) {
      close(impl_->listen_fd_);
      impl_->listen_fd_ = -1;
      Log("Initialize listen bind/listen failed for " + name + " (loopback "
          "port may be short-lived; bytes moved locally anyway)");
      return SUCCESS;
    }
    impl_->running_ = true;
    impl_->accept_thread_ = std::thread(&AdxlEngineImpl::AcceptLoop, impl_.get());
  }
  Log("Initialize OK local_engine=" + name);
  for (const auto &kv : options) {
    Log("  option " + std::string(kv.first.GetString()) + "=" +
        std::string(kv.second.GetString()));
  }
  return SUCCESS;
}

void AdxlEngine::Finalize() {
  if (!impl_) return;
  impl_->running_ = false;
  if (impl_->listen_fd_ >= 0) {
    shutdown(impl_->listen_fd_, SHUT_RDWR);
    close(impl_->listen_fd_);
    impl_->listen_fd_ = -1;
  }
  if (impl_->accept_thread_.joinable()) impl_->accept_thread_.join();
  std::lock_guard<std::mutex> lk(impl_->conn_mu_);
  for (auto &kv : impl_->conn_fd_) {
    if (kv.second >= 0) close(kv.second);
  }
  impl_->conn_fd_.clear();
}

Status AdxlEngine::RegisterMem(const MemDesc &mem, MemType type,
                               MemHandle &mem_handle) {
  MemReg r;
  r.addr = mem.addr;
  r.len = mem.len;
  r.type = type;
  {
    std::lock_guard<std::mutex> lk(impl_->reg_mu_);
    impl_->regs_.push_back(r);
  }
  mem_handle = (void *)mem.addr;
  Log("RegisterMem addr=0x" + std::to_string(mem.addr) + " len=" +
      std::to_string(mem.len) + " type=" +
      (type == MEM_DEVICE ? "DEVICE" : "HOST"));
  return SUCCESS;
}

Status AdxlEngine::DeregisterMem(MemHandle mem_handle) {
  std::lock_guard<std::mutex> lk(impl_->reg_mu_);
  for (auto it = impl_->regs_.begin(); it != impl_->regs_.end(); ++it) {
    if ((void *)it->addr == mem_handle || it->addr == (uintptr_t)mem_handle) {
      impl_->regs_.erase(it);
      return SUCCESS;
    }
  }
  return SUCCESS;
}

Status AdxlEngine::Connect(const AscendString &remote_engine,
                           int32_t timeout_in_millis) {
  (void)timeout_in_millis;
  std::string remote(remote_engine.GetString());
  int fd = impl_->GetConn(remote);
  if (fd < 0) {
    Log("Connect FAILED remote=" + remote);
    return FAILED;
  }
  Log("Connect OK remote=" + remote);
  return SUCCESS;
}

Status AdxlEngine::Disconnect(const AscendString &remote_engine,
                              int32_t timeout_in_millis) {
  (void)timeout_in_millis;
  std::string remote(remote_engine.GetString());
  int fd = -1;
  {
    std::lock_guard<std::mutex> lk(impl_->conn_mu_);
    auto it = impl_->conn_fd_.find(remote);
    if (it != impl_->conn_fd_.end()) {
      fd = it->second;
      impl_->conn_fd_.erase(it);
    }
  }
  if (fd >= 0) close(fd);
  Log("Disconnect remote=" + remote);
  return SUCCESS;
}

Status AdxlEngine::TransferSync(const AscendString &remote_engine,
                                TransferOp operation,
                                const std::vector<TransferOpDesc> &op_descs,
                                int32_t timeout_in_millis) {
  TransferReq req = nullptr;
  Status s = TransferAsync(remote_engine, operation, op_descs, TransferArgs(),
                           req);
  if (s != SUCCESS) return s;
  TransferStatus st = TransferStatus::WAITING;
  int64_t deadline_ms = timeout_in_millis > 0 ? timeout_in_millis : 1000;
  auto start = std::chrono::steady_clock::now();
  while (true) {
    GetTransferStatus(req, st);
    if (st != TransferStatus::WAITING) break;
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count() > deadline_ms) {
      return TIMEOUT;
    }
    usleep(200);
  }
  return (st == TransferStatus::COMPLETED) ? SUCCESS : FAILED;
}

Status AdxlEngine::TransferAsync(const AscendString &remote_engine,
                                 TransferOp operation,
                                 const std::vector<TransferOpDesc> &op_descs,
                                 const TransferArgs &optional_args,
                                 TransferReq &req) {
  (void)optional_args;
  std::string remote(remote_engine.GetString());
  if (op_descs.empty()) {
    req = nullptr;
    return SUCCESS;
  }
  bool local_target = (remote == impl_->local_name_);
  if (local_target) {  // 同机拷贝：直接搬
    for (const auto &d : op_descs) {
      if (operation == WRITE) {
        memcpy((void *)d.remote_addr, (void *)d.local_addr, d.len);
      } else {
        memcpy((void *)d.local_addr, (void *)d.remote_addr, d.len);
      }
    }
    req = nullptr;
    Log("TransferAsync local-copy op=" + std::to_string((int)operation) +
        " descs=" + std::to_string(op_descs.size()) + " -> COMPLETED");
    return SUCCESS;
  }
  auto task = impl_->RunTransfer(remote, operation, op_descs);
  req = (void *)task->seq;
  Log("TransferAsync SUBMIT seq=" + std::to_string(task->seq) + " op=" +
      std::to_string((int)operation) + " remote=" + remote + " descs=" +
      std::to_string(op_descs.size()));
  return SUCCESS;
}

Status AdxlEngine::GetTransferStatus(const TransferReq &req,
                                     TransferStatus &status) {
  if (req == nullptr) {
    status = TransferStatus::COMPLETED;
    return SUCCESS;
  }
  uint64_t seq = (uint64_t)req;
  std::lock_guard<std::mutex> lk(impl_->task_mu_);
  auto it = impl_->tasks_.find(seq);
  if (it == impl_->tasks_.end()) {
    status = TransferStatus::FAILED;
    return SUCCESS;
  }
  status = it->second->status;
  return SUCCESS;
}

Status AdxlEngine::MallocMem(MemType type, size_t size, void **ptr) {
  (void)type;
  if (!ptr) return PARAM_INVALID;
  void *m = malloc(size);
  if (!m) return RESOURCE_EXHAUSTED;
  {
    std::lock_guard<std::mutex> lk(g_heap_mu);
    g_heap[m] = size;
  }
  *ptr = m;
  Log("MallocMem size=" + std::to_string(size) + " -> " +
      std::to_string(reinterpret_cast<uintptr_t>(m)));
  return SUCCESS;
}

Status AdxlEngine::ExportToShareableHandle(void *addr,
                                           ShareableHandle &handle) {
  std::lock_guard<std::mutex> lk(g_heap_mu);
  auto it = g_heap.find(addr);
  if (it == g_heap.end()) {
    return PARAM_INVALID;  // 非 MallocMem 分配或已释放
  }
  // 本机同址语义（无真 HBM 搬运）：addr+len 编码进 128B fabric handle
  memset(handle.data, 0, sizeof(handle.data));
  *reinterpret_cast<uintptr_t *>(handle.data) =
      reinterpret_cast<uintptr_t>(addr);
  *reinterpret_cast<size_t *>(handle.data + sizeof(uintptr_t)) = it->second;
  return SUCCESS;
}

Status AdxlEngine::FreeMem(void *ptr) {
  std::lock_guard<std::mutex> lk(g_heap_mu);
  auto it = g_heap.find(ptr);
  if (it == g_heap.end()) {
    return PARAM_INVALID;
  }
  g_heap.erase(it);
  free(ptr);
  return SUCCESS;
}

Status AdxlEngine::GetCapability(FeatureType feature_type, int32_t &value) {
  if (feature_type == FeatureType::AUTO_CONNECT) {
    value = 1;  // 支持 auto-connect（走真源码 auto_connect 管理路径，风险靶区）
    return SUCCESS;
  }
  if (feature_type == FeatureType::CLIENT_SERVER_COMM) {
    value = 0;
    return SUCCESS;
  }
  return UNSUPPORTED;
}

}  // namespace adxl
