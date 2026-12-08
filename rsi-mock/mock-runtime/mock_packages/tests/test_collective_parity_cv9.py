from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

MOCK_PKGS = Path(__file__).resolve().parents[1]
if str(MOCK_PKGS) not in sys.path:
    sys.path.insert(0, str(MOCK_PKGS))

from mock_hcom import collective_parity as cv9


class CollectiveParityCV9Tests(unittest.TestCase):
    def setUp(self) -> None:
        cv9.reset_events()
        cv9.enable_in_memory(True)
        os.environ.pop("MOCK_COLLECTIVE_PARITY_DIR", None)

    def tearDown(self) -> None:
        cv9.enable_in_memory(False)
        cv9.reset_events()
        os.environ.pop("MOCK_COLLECTIVE_PARITY_DIR", None)

    def test_balanced_ranks_pass_parity(self) -> None:
        for rk in (0, 1):
            cv9.record_collective("all_reduce", group="dp", rank=rk, world_size=2, step=1)
            cv9.record_collective("all_to_all", group="ep", rank=rk, world_size=2, step=1)
        res = cv9.verify_collective_parity(cv9.get_events())
        self.assertTrue(res["passed"])
        self.assertEqual(res["verdict"], "PARITY_OK")
        self.assertEqual(res["ranks_observed"], [0, 1])
        self.assertEqual(res["mismatches"], [])

    def test_moe_comm_split_detected_as_op_sequence_mismatch(self) -> None:
        # Rank 0 takes ALLTOALL; Rank 1 takes MC2 dispatch+combine in same EP group & step
        cv9.record_collective("all_to_all", group="ep", rank=0, world_size=2, step=3)
        cv9.record_collective("npu_moe_distribute_dispatch", group="ep", rank=1, world_size=2, step=3)
        cv9.record_collective("npu_moe_distribute_combine", group="ep", rank=1, world_size=2, step=3)

        res = cv9.verify_collective_parity(cv9.get_events())
        self.assertFalse(res["passed"])
        self.assertEqual(res["verdict"], "COLLECTIVE_ASYMMETRY")
        self.assertEqual(len(res["mismatches"]), 1)
        mm = res["mismatches"][0]
        self.assertEqual(mm["kind"], "OP_SEQUENCE_MISMATCH")
        self.assertEqual(mm["group"], "ep")
        self.assertEqual(mm["step"], 3)
        self.assertEqual(mm["sequences_by_rank"]["0"], ["ALLTOALL"])
        self.assertEqual(mm["sequences_by_rank"]["1"], ["MC2_DISPATCH", "MC2_COMBINE"])

    def test_skipped_all_reduce_detected_as_op_count_mismatch(self) -> None:
        cv9.record_collective("all_reduce", group="dp", rank=0, world_size=2, step=2)
        cv9.record_collective("all_reduce", group="dp", rank=0, world_size=2, step=2)
        cv9.record_collective("all_reduce", group="dp", rank=1, world_size=2, step=2)

        res = cv9.verify_collective_parity(cv9.get_events())
        self.assertFalse(res["passed"])
        self.assertEqual(res["mismatches"][0]["kind"], "OP_COUNT_MISMATCH")

    def test_directory_jsonl_ledger_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["MOCK_COLLECTIVE_PARITY_DIR"] = tmp
            cv9.enable_in_memory(False)
            cv9.record_collective("all_to_all_single", group="ep", rank=0, world_size=2, step=1)
            cv9.record_collective("npu_moe_distribute_dispatch_v2", group="ep", rank=1, world_size=2, step=1)

            res = cv9.verify_collective_parity(tmp)
            self.assertFalse(res["passed"])
            self.assertEqual(res["verdict"], "COLLECTIVE_ASYMMETRY")
            self.assertEqual(cv9.main([tmp]), 1)


if __name__ == "__main__":
    unittest.main()
