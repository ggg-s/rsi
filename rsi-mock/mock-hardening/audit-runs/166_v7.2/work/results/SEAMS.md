# SEAMS

| seam | produced_form | consumed_form | direct(raw) | production | verdict | note |
|---|---|---|---|---|---|---|
| config:worker_raw->scheduler_flat | UniformTypeKVCacheSpecs (worker KV cache config) | AscendMLAAttentionSpec (compress_ratio=4) | ok | ok | SEAM-WITNESSED |  |
| config:two_consumers_scheduler_vs_worker | engine logical config (UniformTypeKVCacheSpecs) | worker reads raw.values()[].compress_ratio=4; scheduler spec=AscendMLAAttentionSpec | FAIL AttributeError | ok | SEAM-WITNESSED |  |
