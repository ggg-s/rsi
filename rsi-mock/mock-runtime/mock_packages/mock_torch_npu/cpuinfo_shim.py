"""F14：让 ``cpuinfo.get_cpu_info()`` 走**同进程直调**，不再 fork 探测子进程。

## 现象（容器内亲验，2026-09-20）

Prefiller 起 TP=2 worker 时，vllm 的遥测线程抛

    Exception in thread Thread-1 (_report_usage_worker):
      vllm/usage/usage_lib.py:217   info = cpuinfo.get_cpu_info()
      json.decoder.JSONDecodeError: Expecting value: line 1 column 2 (char 1)

随后 `multiproc_executor.WorkerProc.wait_for_ready` 判定
"WorkerProc initialization failed due to an exception in a background process"
⟹ 引擎主动 shutdown（**该异常虽在 daemon 线程，却是致命的**：
vllm 监控后台进程异常，线程一死即判 worker 失败）。

## 根因链（逐步亲验）

1. ``cpuinfo.get_cpu_info()`` 的实现是**重新执行自己**来探测硬件
   （``cpuinfo/cpuinfo.py:2743``）：

       command = [sys.executable, __file__, "--json"]
       p1 = Popen(command, stdout=PIPE, stderr=PIPE, stdin=PIPE)
       output = p1.communicate()[0]         # ← 把子进程 stdout 当 JSON
       output = json.loads(output, ...)     # ← 解析失败即抛错

2. **vllm 的 worker 进程会接管自己的 stdout**（日志里可见
   ``(Worker_TP0_EP0 pid=8679) ...`` 前缀 = vllm 的日志转发器在给每行打标）。
   该子进程继承了 worker 已重定向的 stdout fd ⟹ 子进程写出的 JSON
   与 vllm 日志转发器写入的内容**在同一条流上交错** ⟹ ``json.loads`` 拿到
   混杂文本。

   ★证据：两次运行报错位置不同（``char 0`` vs ``char 1``）—— 交叉写入是
   **并发**的，污染长度可变，排除"固定前缀"假设。

3. 与 ``sitecustomize`` 的关系：本仓的 sitecustomize 已加"探测子进程跳过"
   守卫（见该文件 F13 段），使**子进程自身不再装载 mock**；但**无法改变
   子进程继承的 stdout fd 已被 vllm 接管**这一事实
   ⟹ 该守卫是**必要不充分**的，仍会污染。（★这是 F13 → F14 的递进。）

## 契约与语义判据

真源码里 ``cpuinfo`` **全局只有 1 个 import、1 个调用点**
（``vllm/usage/usage_lib.py:16`` import + ``:217`` 调用），用途是
**遥测上报**收集 CPU 型号/核数（``self.num_cpu`` / ``self.cpu_type`` /
``self.cpu_family_model_stepping``）。

⟹ 返回值语义 = **一个描述本机 CPU 的 dict**。同进程直调
``cpuinfo.cpuinfo._get_cpu_info_internal()`` 产出的 dict **与 fork 路径同源
同格式**（fork 路径即"在子进程里调这个函数再 JSON 序列化回来"）
⟹ 语义**完全等价**，只是省掉了"序列化+走管道"这一步。

★合规性（方案 B）：被替换的是 **cpuinfo 伸向"进程模型"的那只手**
（fork + 管道），不改变任何业务逻辑；且本项属**环境信息采集**，
与 910B 硬件无关、与 vllm 业务无关 ⟹ 替换不影响"代码路径一致性"。

## 为什么不改 sitecustomize 而改这里

sitecustomize 只能控制"子进程是否装 mock"，控制不了"子进程的 stdout
被谁接管"。而本项**从源头消除 fork**，是唯一确定性的修法。
"""
from __future__ import annotations

import sys
from typing import Any

_installed = False


def install() -> None:
    """把 ``cpuinfo.get_cpu_info`` 换成同进程直调（幂等）。

    cpuinfo 不在场（本机未装）时静默跳过 —— 真源码 import 它时自然会走原路。
    """
    global _installed
    if _installed:
        return

    mod = sys.modules.get("cpuinfo")
    if mod is None:
        try:
            import cpuinfo as mod  # type: ignore[no-redef]
        except ImportError:
            _installed = True
            return

    if getattr(mod.get_cpu_info, "_mock_no_fork", False):
        _installed = True
        return

    try:
        from cpuinfo import cpuinfo as _impl  # 子模块，含下划线私有函数
    except ImportError:
        _installed = True
        return

    orig = mod.get_cpu_info

    def get_cpu_info() -> dict:
        """同进程直调实现（不 fork）；失败则回落到原生实现。"""
        try:
            return _impl._get_cpu_info_internal()
        except Exception:  # noqa: BLE001 - 极端平台回落原实现（含 fork）
            return orig()

    get_cpu_info._mock_no_fork = True        # type: ignore[attr-defined]
    get_cpu_info._mock_orig = orig           # type: ignore[attr-defined]
    mod.get_cpu_info = get_cpu_info
    _installed = True


def is_installed() -> bool:
    """是否已替换（供测试观测）。"""
    return _installed