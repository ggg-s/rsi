| surface | unsubmitted_ok | submitted_unreg | registered | completed | verdict | na_reason |
|---|---|---|---|---|---|---|
| worker:save_barrier | True | 0 | 0 | 0 | NA | synchronous barrier is request_queue.join() at pool_worker.py:1451; driving the real send thread executes the hardware store leaf (m_store.put) which is out of scope |
| backend:completion_drain | True | 0 | 1 | 1 | NA | poll-based registry: flush drains *finished* only; in-flight not synchronised by design (caller uses request_queue.join() at the save barrier). measured gap=True |
| scheduler:finish | True | 0 | 0 | 0 | NA | full scheduler/RPC engine not instantiated in runner |
| producer:handoff | True | 0 | 0 | 0 | NA | Mooncake P->D handshake requires live side-channel sockets |
| allocator:alloc | True | 0 | 0 | 0 | NA | KV cache manager not instantiated (no NPU/allocator) |
| executor:complete | True | 0 | 0 | 0 | NA | model executor not instantiated (off-scope compute) |
