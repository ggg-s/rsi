#!/usr/bin/env python3
# 探 mooncake.store 模块公开方法签名（真实 pybind 对象）
import sys, inspect
sys.path.insert(0, "/mock_910b/_mc_build/skb_install")
import mooncake.store as st
print("module:", st.__file__)
print("public attrs:", [a for a in dir(st) if not a.startswith("_")])
print()
cls = st.MooncakeDistributedStore
print("class:", cls)
all_m = [a for a in dir(cls) if not a.startswith("_")]
print("methods:", all_m)
for name in ["put", "get", "get_buffer", "is_exist", "remove", "setup",
             "mount_segment", "unmount_segment", "health_check", "close",
             "batch_put", "batch_get", "put_batch", "get_batch",
             "batch_put_tensor", "batch_get_tensor", "put_tensor", "get_tensor",
             "alloc_from_mem_pool", "unmount_and_free_segment"]:
    if hasattr(cls, name):
        fn = getattr(cls, name)
        try:
            doc = fn.__doc__ or ""
        except Exception as e:
            doc = "<nodoc %s>" % e
        print("--- %s ---" % name)
        print("   doc:", doc.splitlines()[:3])
try:
    import mooncake.store as st2
    rc = st2.ReplicateConfig
    print("ReplicateConfig ctor:", rc)
    print("ReplicateConfig attrs:", [a for a in dir(rc) if not a.startswith("_")])
except Exception as e:
    print("ReplicateConfig err:", repr(e))
print("DONE")
