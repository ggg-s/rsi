# CONSERVATION

| law | phase | observed | expected | sources | verdict |
|---|---|---|---|---|---|
| store_partial_skip:D-store-1 | store | 2 | 7 | sched.store_ledger[g0] (real CPU block writes) / token arithmetic (TOTAL-DEC)//(block_size*ratio) | VIOLATED |
| store_partial_skip:control | store | 7 | 7 | sched.store_ledger[g0] under ratio-aware control / token arithmetic (TOTAL-DEC)//(block_size*ratio) | OK |
