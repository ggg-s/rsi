# LIFECYCLE_GATE — phase gate (G0 gated instance)



## group G0

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 6/6 | OK |
| finish_or_preempt | logical_block | 6/6 | OK |
| evict_flush_reset | logical_block | 6/6 | OK |

## group G1

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 3/3 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 2/3 | OK |
| load_submit | logical_block | 2/3 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/3 | OK |
| finish_or_preempt | logical_block | 3/3 | OK |
| evict_flush_reset | logical_block | 3/3 | OK |

## group G2

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/6 | OK |
| finish_or_preempt | logical_block | 3/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |

## group G3

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 2/6 | OK |
| finish_or_preempt | logical_block | 2/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |

## group G4

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/6 | OK |
| finish_or_preempt | logical_block | 3/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |
