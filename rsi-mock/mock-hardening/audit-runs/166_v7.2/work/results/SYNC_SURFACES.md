# SYNC_SURFACES — barrier four-state per data-path hop

Source: stage-4 live 400 ms DMA-delay probe (real queues/event tables/
ref counts; leaf = real memmove + controllable delay). Re-assembled by
stage5_gate.py.

| hop | object | unsubmitted=0 | submitted | registered | completed | signed | control | verdict |
|---|---|---|---|---|---|---|---|---|
| scheduler | SimpleCPUOffloadScheduler | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| producer | _DelayedEvent | True | 0 | 0 | 1 | False | NA | NA |
| allocator | BlockPool | True | 1 | 1 | 1 | False | True | COVERED |
| worker | SimpleCPUOffloadNPUWorker | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| executor | NPUDmaCopyBackend | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| backend | FakeStream | True | 0 | 1 | 1 | True | True | WINDOW_GAP |

| hop | object | submit | register | complete |
|---|---|---|---|---|
| scheduler | str | add_request | update_state_after_alloc | _process_store_completion |
| producer | str | _do_move | _store_events.append | store_stream.wait_event |
| allocator | str | allocate | get_new_blocks | free_blocks |
| worker | str | bind_connector_metadata | _store_events.append | build_connector_worker_meta |
| executor | str | execute | register_event | wait_event |
| backend | str | copy_blocks | stream.record_event | stream.wait_event |
