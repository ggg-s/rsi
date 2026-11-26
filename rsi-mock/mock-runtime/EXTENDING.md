# 扩展指南：把 mock 接到另一家硬件

当前 mock 只实现了华为昇腾 910B。本文说明如何接昇腾 950、NVIDIA、平头哥等。

---

## 一、先明确「要提供什么」

上层框架（vllm / vllm-ascend 或等价物）不关心底下是哪家的卡，它只用这几类能力。
mock 后端要做的，就是把这八类能力换成 CPU 等价实现：

| 能力 | 上层用它做什么 | 昇腾上的对应物 |
|---|---|---|
| `operators` | 前向计算 | `torch.ops._C_ascend.*`、`torch_npu` 算子 |
| `memory` | 建 KV cache、查显存水位 | `torch.npu.mem_get_info`、HBM 分配器 |
| `comm` | TP/DP/EP 集合通信 | HCCL（`torch.distributed` 后端） |
| `ipc` | P/D 分离的数据面传输 | Mooncake + Ascend 直传（adxl） |
| `device_query` | 启动期探测设备型号/数量 | `npu-smi`、`/dev/davinci*` |
| `runtime_objects` | 异步执行、图捕获 | Event / Stream / NPUGraph |
| `custom_ops` | 框架私有算子 | `vllm_ascend_C.so` 里的 `_C_ascend` |
| `weight_loading` | 模型权重加载（含量化打包） | safetensors + w4a8 打包 |

**判断标准只有一条：替换后，上层代码的调用次数、张量 shape、dtype、调用顺序完全不变。**
做不到这一条，mock 就失去了意义 —— 它验的就不是真实代码路径了。

---

## 二、实现一个新后端

### 步骤 1：照 `mock_backends/ascend.py` 写 `mock_backends/<vendor>.py`

最小实现是一个 `BackendInfo` 加一个带 `install()` 的类：

```python
from .base import BackendInfo

INFO = BackendInfo(
    name="cuda",
    vendor="NVIDIA",
    description="把 CUDA 算子、显存、NCCL、设备查询替换为 CPU 等价实现。",
    provides={
        "operators": ["mock_cuda.ops"],
        "memory": ["mock_cuda.memory"],
        "comm": ["mock_cuda.nccl"],
        # 未提供的能力就留空 —— 声明错比不声明更坏
    },
    limits=(
        "算子返回值数值与真机不一致",
        "只覆盖 XXX 版本触发的算子面",
    ),
)


class CudaBackend:
    @property
    def info(self) -> BackendInfo:
        return INFO

    def install(self, *, watermark_gb=None, strict=True) -> None:
        from mock_cuda import bootstrap
        bootstrap.install(watermark_gb, strict=strict)


BACKEND = CudaBackend()


def get_backend() -> CudaBackend:
    return BACKEND
```

### 步骤 2：在 `mock_backends/__init__.py` 登记

```python
_BUILTIN = {
    "ascend": "mock_backends.ascend:get_backend",
    "cuda": "mock_backends.cuda:get_backend",   # ← 加这一行
}
```

### 步骤 3：实现替身包

照 `mock_torch_npu` 的组织方式建自己的包。核心是三类手段：

**① 模块替换** —— 在 `sys.modules` 里塞桩模块，让 `import torch_npu` 拿到的不是真包。
适用于「整个库都是硬件」的情况。

**② 函数补丁** —— 只替换 `torch.cuda.*` 这类命名空间下的具体函数。
适用于「库的骨架有用、只有落在设备上的那部分要换」。

**③ 私有后端注册** —— PyTorch 的 `PrivateUse1` 机制可以注册一个新设备名，
让 `torch.empty(..., device="cuda")` 张量能被 CPU 认。昇腾后端走的这条路，
CUDA 后端大概率不需要（CUDA 设备名是内置的）。

### 步骤 4：自检

```bash
MOCK_BACKEND=cuda PYTHONPATH=mock_packages python -m mock_backends.verify
```

声明了却导不进来的模块会列出来并返回非零退出码。**必须清零再往下走** ——
否则使用方会以为某能力可用，实际一到那条路径就崩。

---

## 三、最容易踩的三个坑

**坑一：拦截按名字匹配，上游改名就静默失效。**
昇腾后端在 v0.23 → v0.30 升级时，按函数名建立的拦截清单被上游重构绕过两次。
症状不是报错，是「跑起来了但拦截没生效」，输出全是假绿灯。
**对策**：拦截判据优先用**结构性入口**（如 `EXEC_NPU_CMD` 宏、`direct_register_custom_op` 唯一入口、
张量设备谓词），名字清单只能作兜底层，且必须写明「未命中即什么行为」。

**坑二：设备探测子进程会继承环境变量，污染父进程。**
昇腾后端踩过：`cpuinfo.py --json` 之类的第三方探测脚本继承了 `PYTHONPATH`，
在子进程里又装了一遍 mock，把日志打到 stdout，导致父进程解析 JSON 失败、引擎起不来。
**对策**：所有会 fork 子进程的地方都要考虑注入隔离，见 `sitecustomize.py` 里的处理。

**坑三：假权重需要真权重才能生成。**
`scripts/gen_fake_weights.py --real <path>` 从真权重的 `.safetensors` header
只读 shape。没有真权重就没有假权重。新硬件后端如果权重格式不同（比如 safetensors 换成别的），
要相应改这个生成器。

---

## 四、不要做什么

- **不要为了「看起来完整」把没实现的能力写进 `provides`** —— 自检会抓，但抓不到的是「导入了但行为不对」。
- **不要改上层的业务逻辑**（调度、KV 管理、P/D 决策）。那些是真跑的验证对象，改了就没意义了。
- **不要模拟硬件性能**。定位是 qemu 角色，不是硬件模拟器。

---

## 五、和加严层的关系

加严层（独立仓 `hardening`）通过 `hardening.attach.attach_mock()` 探测并挂接观测点。
它认的是**四类观测点的鸭子接口**，不是具体包名：

| 观测点 | 你的后端要实现什么 |
|---|---|
| `kv_contract` | 一个模块，有 `install_content_validator(fn)` / `install_structure_validator(fn)` / `install_validators(**kw)` |
| `comm_ledger` | 一个模块，有 `get_ledger()`，返回对象有 `snapshot()` |
| `runtime_pool` | 一个模块，其 `FakeEvent._live` / `FakeStream._live` 是集合 |
| `offload_hook` | 一个模块，有 `_offload_hook_installed` 标记与 offload 挂点 |

**不实现也能跑**，只是加严层会对相应检查项判 NA。
想支持哪一类加严校验，就实现对应的观测点。

要改挂接映射，编辑加严仓的 `hardening/attach.py` 里的 `_MOCK_PROVIDER_MAP`
（它按 `模块路径 -> 观测点名` 映射）。两仓不需要同时改代码 ——
加严仓单方面改映射即可适配你的新后端。
