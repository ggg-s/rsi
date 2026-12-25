"""Unit tests for deterministic AST static program-analysis fact extraction."""

from __future__ import annotations

import unittest

from rsi_analysis.core.static_facts import extract_pr_static_facts


class _FakeRepo:
    def __init__(self, files: dict[str, str]):
        self._files = files
        self.files = tuple(files.keys())

    def _source_text(self, path: str) -> str:
        return self._files.get(path, "")


class _FakeComparison:
    def __init__(self, diffs: dict[str, list[str]], page_size: int = 60):
        self._diffs = diffs
        self._page_size = page_size

    def read_change(self, path: str, offset: int = 0) -> dict:
        lines = self._diffs.get(path, [])
        window = lines[offset : offset + self._page_size]
        nxt = offset + self._page_size if offset + self._page_size < len(lines) else None
        return {"path": path, "offset": offset, "lines": window, "total_lines": len(lines), "next_offset": nxt}


class StaticFactsTest(unittest.TestCase):
    def test_cross_package_init_import_cycle_detected(self) -> None:
        files = {
            "pkg/__init__.py": "",
            "pkg/dist/__init__.py": "",
            "pkg/dist/state.py": "from pkg.ops.sub import helper\nclass State: pass\n",
            "pkg/ops/__init__.py": "import pkg.ops.core\n",
            "pkg/ops/sub.py": "def helper(): return 1\n",
            "pkg/ops/core.py": "from pkg.dist.state import State\n",
        }
        repo = _FakeRepo(files)
        comp = _FakeComparison({"pkg/dist/state.py": ["@@ -1,1 +1,2 @@", "+from pkg.ops.sub import helper"]})
        facts = extract_pr_static_facts(repo, comp, ["pkg/dist/state.py"])
        self.assertIn("import_cycles", facts)
        cycle = facts["import_cycles"][0]["cycle"]
        self.assertEqual(cycle[0], "pkg/dist/state.py")
        self.assertEqual(cycle[-1], "pkg/dist/state.py")
        self.assertIn("pkg/ops/__init__.py", cycle)

    def test_type_checking_import_not_flagged_as_cycle(self) -> None:
        files = {
            "pkg/a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg.b import B\nclass A: pass\n",
            "pkg/b.py": "from pkg.a import A\nclass B: pass\n",
        }
        repo = _FakeRepo(files)
        comp = _FakeComparison({"pkg/a.py": ["@@ -1,1 +1,3 @@", "+    from pkg.b import B"]})
        facts = extract_pr_static_facts(repo, comp, ["pkg/a.py"])
        self.assertNotIn("import_cycles", facts)

    def test_attribute_type_split_with_tensor_usage_and_diff_pagination(self) -> None:
        src = (
            "import torch\n"
            "class Runner:\n"
            "    def copy(self):\n"
            "        return self._drafts.shape[1]\n"
            "    def skip(self):\n"
            "        self._drafts = [[] for _ in range(2)]\n"
        )
        # Put the modified line past page 1 (page_size=2) to verify offset pagination
        diff_lines = [
            "@@ -1,2 +1,2 @@",
            " import torch",
            " class Runner:",
            "@@ -6,1 +6,1 @@",
            "+        self._drafts = [[] for _ in range(2)]",
        ]
        repo = _FakeRepo({"pkg/runner.py": src})
        comp = _FakeComparison({"pkg/runner.py": diff_lines}, page_size=2)
        facts = extract_pr_static_facts(repo, comp, ["pkg/runner.py"])
        self.assertIn("attribute_type_splits", facts)
        hit = facts["attribute_type_splits"][0]
        self.assertEqual(hit["class"], "Runner")
        self.assertEqual(hit["attr"], "_drafts")
        self.assertEqual(hit["types"], ["list", "tensor"])

    def test_triton_unclamped_vs_clamped_index(self) -> None:
        unclamped_src = (
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\n"
            "def k_bad(slot_ptr, stride):\n"
            "    slot_idx = tl.load(slot_ptr)\n"
            "    off = slot_idx * stride\n"
            "    return off\n"
        )
        clamped_src = (
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\n"
            "def k_good(slot_ptr, stride):\n"
            "    slot_idx = tl.load(slot_ptr)\n"
            "    slot_idx = tl.maximum(slot_idx, 0)\n"
            "    off = slot_idx * stride\n"
            "    return off\n"
        )
        repo = _FakeRepo({"pkg/bad.py": unclamped_src, "pkg/good.py": clamped_src})
        comp = _FakeComparison({})
        facts_bad = extract_pr_static_facts(repo, comp, ["pkg/bad.py"])
        facts_good = extract_pr_static_facts(repo, comp, ["pkg/good.py"])
        self.assertIn("triton_kernel_hazards", facts_bad)
        self.assertEqual(facts_bad["triton_kernel_hazards"][0]["variable"], "slot_idx")
        self.assertNotIn("triton_kernel_hazards", facts_good)

    def test_context_guard_hazard_unguarded_vs_guarded(self) -> None:
        src = (
            "def bad():\n"
            "    return get_forward_context().attn_metadata\n"
            "def good():\n"
            "    if not is_forward_context_available():\n"
            "        return None\n"
            "    return get_forward_context().attn_metadata\n"
        )
        repo = _FakeRepo({"pkg/ctx.py": src})
        comp = _FakeComparison({"pkg/ctx.py": ["@@ -1,6 +1,6 @@", "+    return get_forward_context().attn_metadata"]})
        facts = extract_pr_static_facts(repo, comp, ["pkg/ctx.py"])
        self.assertIn("context_guard_hazards", facts)
        names = [h["function"] for h in facts["context_guard_hazards"]]
        self.assertIn("bad", names)
        self.assertNotIn("good", names)

    def test_compiled_kernel_arity_mismatch_detected(self) -> None:
        bad_src = (
            "import triton\n"
            "class Plan:\n"
            "    def prepare(self, a, b, c):\n"
            "        self._compiled = copy_kernel[(1,)](a, b, c, BLOCK_SIZE=8192)\n"
            "    def run(self, a, b, c):\n"
            "        self._compiled[(4,)](a, b, c)\n"
        )
        good_src = (
            "import triton\n"
            "class Plan:\n"
            "    def prepare(self, a, b, c):\n"
            "        self._compiled = copy_kernel[(1,)](a, b, c, BLOCK_SIZE=8192)\n"
            "        self._consts = (8192,) if 'constexpr' in self._compiled.src.signature.values() else ()\n"
            "    def run(self, a, b, c):\n"
            "        self._compiled[(4,)](a, b, c, *self._consts)\n"
        )
        repo = _FakeRepo({"pkg/bad.py": bad_src, "pkg/good.py": good_src})
        comp = _FakeComparison({})
        facts_bad = extract_pr_static_facts(repo, comp, ["pkg/bad.py"])
        facts_good = extract_pr_static_facts(repo, comp, ["pkg/good.py"])
        self.assertIn("triton_kernel_hazards", facts_bad)
        self.assertEqual(facts_bad["triton_kernel_hazards"][0]["kind"], "compiled_kernel_arity_mismatch")
        self.assertEqual(facts_bad["triton_kernel_hazards"][0]["dropped_kwargs"], ["BLOCK_SIZE"])
        self.assertNotIn("triton_kernel_hazards", facts_good)

    def test_changed_attribute_consumers_finds_untouched_methods_and_derived_attrs(self):
        src = (
            "class PoolHost:\n"
            "    def __init__(self, anchor):\n"
            "        self.page_size = anchor.logical_page_size\n"
            "        self.stride_bytes = self.page_size * 128\n"
            "\n"
            "    def get_page_indices(self, idx):\n"
            "        return idx // self.page_size\n"
            "\n"
            "    def transfer_direct(self, src, dst):\n"
            "        return (src, dst, self.stride_bytes)\n"
        )
        diff = "@@ -3,1 +3,1 @@\n-        self.page_size = anchor.page_size\n+        self.page_size = anchor.logical_page_size\n"
        repo = _FakeRepo({"pkg/pool.py": src})
        comp = _FakeComparison({"pkg/pool.py": diff.splitlines()})
        facts = extract_pr_static_facts(repo, comp, ["pkg/pool.py"])
        self.assertIn("changed_attribute_consumers", facts)
        entry = facts["changed_attribute_consumers"][0]
        self.assertEqual(entry["class"], "PoolHost")
        self.assertEqual(entry["attribute"], "self.page_size")
        self.assertIn("self.stride_bytes", entry["derived_attributes"])
        methods = [c["method"] for c in entry["untouched_consumers"]]
        self.assertIn("get_page_indices", methods)
        self.assertIn("transfer_direct", methods)

    def test_changed_attribute_consumers_resolves_cross_boundary_callee_and_peer_buffer(self):
        host_src = (
            "from native_ext import transfer_pages_direct\n"
            "class HostCache:\n"
            "    def __init__(self, anchor, dev_pool):\n"
            "        self.dev_pool = dev_pool\n"
            "        self.page_size = anchor.logical_page_size\n"
            "        self.host_buf = [0] * self.page_size\n"
            "        self.packed_dev_bufs = [self.dev_pool.key_buf]\n"
            "\n"
            "    def _page_ids(self, host_idx, dev_idx):\n"
            "        return host_idx // self.page_size, dev_idx // self.page_size\n"
            "\n"
            "    def load_layer(self, dev_pool, host_idx, dev_idx):\n"
            "        hp, dp = self._page_ids(host_idx, dev_idx)\n"
            "        transfer_pages_direct(self.host_buf, dev_pool.key_buf, hp, dp, page_size=1)\n"
            "\n"
            "    def backup_all(self, host_idx, dev_idx):\n"
            "        hp, dp = self._page_ids(host_idx, dev_idx)\n"
            "        transfer_pages_direct(self.packed_dev_bufs, self.host_buf, dp, hp, page_size=1)\n"
        )
        dev_pool_src = (
            "class DevPool:\n"
            "    @property\n"
            "    def key_buf(self):\n"
            "        return self.sub_cache.data_buf\n"
        )
        sub_cache_src = (
            "class SubCache:\n"
            "    def __init__(self, page_size):\n"
            "        self.data_buf = [0] * page_size\n"
        )
        cu_src = "void transfer_pages_direct(void* src, void* dst, int hp, int dp, int page_size) {}\n"
        diff = "@@ -5,1 +5,1 @@\n-        self.page_size = anchor.page_size\n+        self.page_size = anchor.logical_page_size\n"
        repo = _FakeRepo({
            "python/pkg/host_cache.py": host_src,
            "python/pkg/dev_pool.py": dev_pool_src,
            "python/pkg/sub_cache.py": sub_cache_src,
            "csrc/io/transfer.cu": cu_src,
        })
        comp = _FakeComparison({"python/pkg/host_cache.py": diff.splitlines()})
        facts = extract_pr_static_facts(repo, comp, ["python/pkg/host_cache.py"])
        entry = facts["changed_attribute_consumers"][0]
        cb = entry.get("cross_boundary_targets") or []
        cb_paths = {t["path"] for t in cb}
        self.assertIn("csrc/io/transfer.cu", cb_paths)
        self.assertIn("python/pkg/dev_pool.py", cb_paths)
        self.assertIn("python/pkg/sub_cache.py", cb_paths)
        win_methods = {w["method"] for w in (entry.get("dual_consumer_windows") or [])}
        self.assertIn("load_layer", win_methods)
        self.assertIn("backup_all", win_methods)

    def test_thread_lock_asymmetry_teardown_pairing_and_exception_fd_leaks(self):
        base_conn_src = (
            "class BaseHandle:\n"
            "    def clear(self):\n"
            "        with self._state_lock:\n"
            "            self.mgr.active_items.pop(self.key, None)\n"
        )
        worker_conn_src = (
            "from pkg.base_conn import BaseHandle\n"
            "class SubManager:\n"
            "    def worker_loop(self, key):\n"
            "        rows = self.active_items[key].values() if key in self.active_items else []\n"
            "        for _ in rows:\n"
            "            pass\n"
            "        if key in self.active_items:\n"
            "            self.active_items.pop(key)\n"
        )
        sched_src = (
            "from pkg.fd_helper import exchange_handles\n"
            "class SchedulerMixin:\n"
            "    def finish_normal(self, item):\n"
            "        item.transfer_sender.clear()\n"
            "\n"
            "    def release_aborted_waiting(self, item):\n"
            "        sender = getattr(item, 'transfer_sender', None)\n"
            "        if sender is not None:\n"
            "            sender.abort()\n"
        )
        fd_helper_src = (
            "import os\n"
            "def exchange_handles(peers, errors):\n"
            "    received_fds = {}\n"
            "    for p in peers:\n"
            "        received_fds[p] = 42\n"
            "    if errors:\n"
            "        raise RuntimeError('receive failed')\n"
            "    if len(received_fds) < 2:\n"
            "        for fd in received_fds.values():\n"
            "            os.close(fd)\n"
            "        raise RuntimeError('missing')\n"
            "    return received_fds\n"
        )
        safe_fd_src = (
            "import os\n"
            "def safe_exchange(peers, errors):\n"
            "    received_fds = {}\n"
            "    ok = False\n"
            "    try:\n"
            "        for p in peers:\n"
            "            received_fds[p] = 42\n"
            "        if errors:\n"
            "            raise RuntimeError('receive failed')\n"
            "        ok = True\n"
            "        return received_fds\n"
            "    finally:\n"
            "        if not ok:\n"
            "            for fd in received_fds.values():\n"
            "                os.close(fd)\n"
        )
        repo = _FakeRepo({
            "pkg/base_conn.py": base_conn_src,
            "pkg/worker_conn.py": worker_conn_src,
            "pkg/sched.py": sched_src,
            "pkg/fd_helper.py": fd_helper_src,
            "pkg/safe_fd.py": safe_fd_src,
        })
        comp = _FakeComparison({})
        facts = extract_pr_static_facts(repo, comp, ["pkg/worker_conn.py", "pkg/sched.py"])
        self.assertIn("thread_lock_asymmetry", facts)
        lock_lines = {h["line"] for h in facts["thread_lock_asymmetry"]}
        self.assertIn(4, lock_lines)
        self.assertIn(8, lock_lines)

        self.assertIn("teardown_pairing_asymmetry", facts)
        td = facts["teardown_pairing_asymmetry"][0]
        self.assertEqual(td["method"], "release_aborted_waiting")
        self.assertEqual(td["handle_field"], "transfer_sender")

        self.assertIn("exception_resource_leaks", facts)
        leak = facts["exception_resource_leaks"][0]
        self.assertEqual(leak["path"], "pkg/fd_helper.py")
        self.assertEqual(leak["container"], "received_fds")

        safe_facts = extract_pr_static_facts(repo, comp, ["pkg/safe_fd.py"])
        self.assertNotIn("exception_resource_leaks", safe_facts)

    def test_callee_pinning_swallowed_bool_restore_and_asymmetric_inflight_drain(self):
        files = {
            "pkg/conn_common.py": (
                "class KVSender:\n"
                "    def clear(self):\n"
                "        self.mgr.state.pop(self.room, None)\n"
                "    def abort(self):\n"
                "        self.mgr.failures[self.room] = 'aborted'\n"
                "    def poll(self):\n"
                "        status = self.check()\n"
                "        if status == State.Success and self.mgr._staging_outstanding.get(self.room, 0) > 0:\n"
                "            return State.Transferring\n"
                "        return status\n"
            ),
            "pkg/prefill_sched.py": (
                "from pkg.conn_common import KVSender\n"
                "class PrefillMixin:\n"
                "    def finish_normal(self, req):\n"
                "        req.disagg_sender.clear()\n"
                "    def release_aborted_req(self, req):\n"
                "        req.disagg_sender.abort()\n"
            ),
            "pkg/rdma_fence.py": (
                "class EngineMgr:\n"
                "    def fence_destinations(self, ptrs, lens):\n"
                "        if self.engine.deregister(ptrs) != 0:\n"
                "            return False\n"
                "        self.fence_gen += 1\n"
                "        try:\n"
                "            rc = self.engine.register(ptrs, lens)\n"
                "        except Exception:\n"
                "            logger.exception('re-register failed')\n"
                "        else:\n"
                "            if rc != 0:\n"
                "                logger.error('re-register rc=%s', rc)\n"
                "        return True\n"
                "    def safe_fence(self, ptrs, lens):\n"
                "        if self.engine.deregister(ptrs) != 0:\n"
                "            return False\n"
                "        self.fence_gen += 1\n"
                "        if self.engine.register(ptrs, lens) != 0:\n"
                "            return False\n"
                "        return True\n"
            ),
        }
        from types import SimpleNamespace
        repo = SimpleNamespace(files=sorted(files), _source_text=lambda p: files.get(p, ""))
        facts = extract_pr_static_facts(repo, None, sorted(files))

        self.assertIn("teardown_pairing_asymmetry", facts)
        td = facts["teardown_pairing_asymmetry"][0]
        self.assertTrue(td.get("callee_definitions"))
        abort_def = next(c for c in td["callee_definitions"] if c["method"] == "abort")
        self.assertEqual(abort_def["path"], "pkg/conn_common.py")
        self.assertFalse(abort_def["invokes_clear_or_pop"])
        self.assertIn("does NOT call clear()/pop()", td["detail"])

        self.assertIn("swallowed_error_on_bool_restore", facts)
        sw = facts["swallowed_error_on_bool_restore"]
        self.assertEqual(len(sw), 1)
        self.assertEqual(sw[0]["function"], "fence_destinations")

        self.assertIn("asymmetric_inflight_drain", facts)
        dr = facts["asymmetric_inflight_drain"]
        self.assertEqual(len(dr), 1)
        self.assertEqual(dr[0]["function"], "poll")
        self.assertEqual(dr[0]["inflight_counter"], "_staging_outstanding")


if __name__ == "__main__":
    unittest.main()
