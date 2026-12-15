# rsi-mock

本模块只执行实验，提供运行时夹具、设备模拟、断言和观测记录。可以单独复制整个目录运行，无需安装分析器、编排器或模型客户端。

## 独立执行

在本目录使用 Python 3.9 或更高版本。CPU 本地模式只需要标准库和探针自身的依赖。指定补丁时还需要系统的 `patch` 命令。

```sh
python3 -B -m unittest discover -s tests
python3 pr_mock_e2e.py --executor local --pr-id example \
  --pr-repo /path/to/repository --case-script /path/to/case_script.py \
  --target-entry package.module.function --evidence-out execution.json
```

SGLang 源码支持 `python/sglang/srt` 和 `sglang/srt` 两种目录结构。每个阶段优先从隔离副本解析包，记录 `sglang_env_adapter.source_root`。有多个候选包或导入指向其他位置时停止实验。探针依赖及设备运行库仍需由执行环境提供，适配器不会自动安装或模拟这些依赖。

探针定义 `run_e2e(phase)`，返回带 `status` 和实际观测值的字典。默认运行 `before_fix`。提供 `--fix-patch /path/to/fix.patch` 后会在临时副本应用补丁并在新进程运行 `after_fix`。仅执行可信探针，临时副本不提供系统安全隔离。

输出协议是 `rsi.execution/v1`。入口命中次数、阶段状态和补丁错误属于实验记录。进程成功表示执行器完成工作，故障是否成立由调用方依据证据判断。执行器不生成全链路审计表，旧的 `--gate-out` 参数已替换为 `--evidence-out`。

完整 910B 模拟使用 `--executor rsimock`，需按下方两个子目录说明准备运行环境、原生库及 vLLM 源码。Python 包提供 `rsi-mock` 命令和夹具，原生运行环境需另外准备，可通过 `--mock-runtime-pkgs`、`--mock-hardening-root` 和 `--vllm-src` 指定。

## 离线教学样例

用五条合成的推理请求记录，演示怎样判断一套新的稳定性检查是否值得采用。每条记录包含服务就绪状态、输出和耗时，两版检查读取完全相同的记录。

### 运行

在本目录运行以下命令。只需 Python 3.7 或更高版本，可在 CPU 上离线运行。

```sh
python3 demo.py
```

### 看懂结果

以一道预期输出为 `4`、耗时预算为 100 毫秒的题目为例。候选检查允许刚好达到预算的响应通过。

| 模拟观测 | v1 仅检查就绪状态 | v2 同时检查输出和耗时 |
| --- | --- | --- |
| 正常响应，80 毫秒 | 通过 | 通过 |
| 正常响应，100 毫秒 | 通过 | 通过 |
| 服务未就绪 | 拦截 | 拦截 |
| 服务就绪，输出变为 `5` | 通过 | 拦截 |
| 输出正确，耗时 145 毫秒 | 通过 | 拦截 |

程序逐条打印观测、判定和拦截原因。评估时再对照样例标签计分。v1 检出 3 个回归中的 1 个，v2 检出全部 3 个，两者对 2 个正常样例均无误报。

`demo.py` 是推理引擎稳定性 RSI（递归自我改进）方案中“比较两版验证策略”的教学样例。输出和耗时都由固定样例提供。这里的结果只描述这五条记录；真实引擎的效果需要在独立封存集和目标硬件上重新评估。

## 910B Mock 两仓（真实实现）

本仓同时收纳 910B mock 分层的两个可独立迭代的仓：

| 目录 | 内容 | 运行关系 |
| --- | --- | --- |
| `mock-runtime/` | 910B 硬件替身 + 装配 + 启动脚本 + 假模型配置 + 硬件后端扩展契约 | 可独立跑，默认不加载任何加严代码 |
| `mock-hardening/` | 加严校验器（CV1~CV9 / H7 / CV6）+ 五类观测点抽象 + 采集/验收脚本 + 测试 | 优先挂 `mock-runtime`；无 mock 时降级为 NA（NA ≠ PASS） |

依赖方向单向：`mock-hardening → mock-runtime`（可选），mock 从不 import 加严层。
两边的适用范围、前置条件与验证门见各自目录的 `README.md`。
