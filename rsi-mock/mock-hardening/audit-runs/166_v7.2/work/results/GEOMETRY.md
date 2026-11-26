# GEOMETRY — producer_span vs consumer_step

## stock consumers (real code: raw block_size step)

| table | width | consumer_step | producer_span | max_tokens | needed | verdict |
|---|---|---|---|---|---|---|
| g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 | 64 | 32 | 128 | 8192 | 256 | VIOLATED |
| g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 64 | 32 | 128 | 8192 | 256 | VIOLATED |
| g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 | 1040 | 32 | 128 | 133120 | 4160 | VIOLATED |
| g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 1040 | 32 | 128 | 133120 | 4160 | VIOLATED |
| g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 | 2 | 32 | 4096 | 8192 | 256 | VIOLATED |
| g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 2 | 32 | 4096 | 8192 | 256 | VIOLATED |
| g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 | 33 | 32 | 4096 | 133120 | 4160 | VIOLATED |
| g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 33 | 32 | 4096 | 133120 | 4160 | VIOLATED |
| g2 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g2 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g4 mgr_index[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 block_table[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 mgr_index[max_model_len] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g4 block_table[max_model_len] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g5 mgr_index[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 block_table[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 mgr_index[max_model_len] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 | 16640 | 8 | 8 | 133120 | 16640 | OK |
| g5 block_table[max_model_len] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 16640 | 8 | 8 | 133120 | 16640 | OK |
## control (ratio-aware consumer step; same-size red test)

| table | width | consumer_step | producer_span | max_tokens | needed | verdict |
|---|---|---|---|---|---|---|
| g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 64 | 128 | 128 | 8192 | 64 | OK |
| g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 64 | 128 | 128 | 8192 | 64 | OK |
| g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 1040 | 128 | 128 | 133120 | 1040 | OK |
| g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 1040 | 128 | 128 | 133120 | 1040 | OK |
| g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 2 | 4096 | 4096 | 8192 | 2 | OK |
| g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 2 | 4096 | 4096 | 8192 | 2 | OK |
| g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 33 | 4096 | 4096 | 133120 | 33 | OK |
| g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 33 | 4096 | 4096 | 133120 | 33 | OK |
| g2 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g2 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g4 mgr_index[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 block_table[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 mgr_index[max_model_len] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g4 block_table[max_model_len] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g5 mgr_index[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 block_table[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 mgr_index[max_model_len] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 16640 | 8 | 8 | 133120 | 16640 | OK |
| g5 block_table[max_model_len] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 16640 | 8 | 8 | 133120 | 16640 | OK |
## lifetime — store handle (real BlockPool free/reuse/null)

| state | readable | value |
|---|---|---|
| allocated | yes | 1 |
| submitted | yes | 1 |
| freed | no | 'RuntimeError' |
| complete_after_free | no | 'RuntimeError' |

read_after_free=False resurrected=False verdict=CLEAN
