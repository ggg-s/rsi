# fake_libascendcl — 假 `libascendcl.so`（A3）

承接 `vllm_ascend_C.so` 中**静态链接直调**的 ACL runtime 符号（doc 34 §1.4 的 5 个）。

## 遮蔽方式

本目录置于 `LD_LIBRARY_PATH` **首位**，使动态链接器优先解析到本假 .so：

```bash
export LD_LIBRARY_PATH=/mock_910b/mock_packages/fake_libascendcl:$LD_LIBRARY_PATH
```

## 遮蔽链（与 D2 假 `libacl_rt.so` 协同）

```
vllm_ascend_C.so
    ├─ dlopen("libopapi.so")      → 假 libopapi.so（阶段 2 的 P1 路径）
    ├─ DT_NEEDED libascendcl.so   → 本假 .so（5 符号）
    └─ DT_NEEDED libruntime.so    → 假 libruntime.so（按需）
```

## 记账

所有入口追加写 `/tmp/mock_acl_ledger.log`，格式 `<op> <bytes>`。该校验器（阶段 5 H5 账本）
与门① 调用计数（阶段 6 J2）读取。

## 语义原则

| 类别 | 符号 | mock 行为 |
|---|---|---|
| 搬移 | `aclrtMemcpyAsync` / `aclrtMemcpyBatchAsync` | **真实执行同机 memcpy**（上层可读到正确数据，对齐 SR7 行为一致） |
| 查询 | `aclGetDeviceCapability`（★无 rt 前缀，3 参返 int64_t*） / `aclrtGetDevice` | 返回稳定 mock 值（vector core = 48） |
| 回调 | `aclrtLaunchHostFunc` | **同步执行**（真硬件异步，mock 取同步保序） |

## 构建

```bash
bash build.sh     # 期望输出：5 符号齐备
```