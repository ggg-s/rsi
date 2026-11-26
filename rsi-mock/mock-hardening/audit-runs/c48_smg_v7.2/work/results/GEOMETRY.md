| table | width | consumer_step | producer_span | max_tokens | needed | verdict |
|---|---|---|---|---|---|---|
| max_num_batched_tokens:c1 | 48 | 128 | 1024 | 6144 | 48 | OK |
| max_num_batched_tokens:c8 | 6 | 1024 | 1024 | 6144 | 6 | OK |
| max_model_len:c1 | 2048 | 128 | 1024 | 262144 | 2048 | OK |
| max_model_len:c8 | 256 | 1024 | 1024 | 262144 | 256 | OK |
| control_floored:c1 | 40 | 128 | 1024 | 5120 | 40 | OK |
| control_floored:c8 | 5 | 1024 | 1024 | 5120 | 5 | OK |

control_unfloored(N=6000): need=6 > width=5 -> RED=True
cache_transfer_granularity=1024; step(c1)=128 step(c8)=1024
