"""Reusable probe: ShmRingBuffer / MessageQueue reader stall produces only generic warnings.

Drives real `vllm.distributed.device_communicators.shm_broadcast.MessageQueue` with:
1. Trigger: a blocked reader fills the ring buffer; verifies that repeated warnings are
   identical generic "No available shared memory broadcast block" messages with 0 rank-ID
   diagnostics.
2. Causal control: when the reader drains normally, 0 stall warnings are emitted.
"""

from __future__ import annotations

import json
import logging
import os
import sys


ENTRY = "vllm.distributed.device_communicators.shm_broadcast.MessageQueue.acquire_read"


def _bootstrap_mock():
    try:
        import mock_bootstrap

        mock_bootstrap.install()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] mock_bootstrap unavailable: {exc}", file=sys.stderr)


class _WarnCollector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def run_probe(phase: str = "before_fix") -> dict:
    _bootstrap_mock()
    os.environ["VLLM_RINGBUFFER_WARNING_INTERVAL"] = "0.05"

    from vllm.distributed.device_communicators import shm_broadcast

    logger = logging.getLogger(shm_broadcast.__name__)
    handler = _WarnCollector()
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.WARNING)

    try:
        # 1. Trigger: writer enqueues beyond max_chunks while reader is blocked (never dequeues)
        mq = shm_broadcast.MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2)
        handle = mq.export_handle()
        reader = shm_broadcast.MessageQueue.create_from_handle(handle, rank=0)
        try:
            mq.enqueue({"step": 0})
            mq.enqueue({"step": 1})
            try:
                mq.enqueue({"step": 2}, timeout=0.25)
            except TimeoutError:
                pass
        finally:
            try:
                reader.buffer.close()
                mq.buffer.close()
            except Exception:
                pass

        trigger_warns = [m for m in handler.messages if "shared memory broadcast" in m.lower() or "ring" in m.lower()]
        has_rank_diag = any("rank" in m.lower() or "pid" in m.lower() for m in trigger_warns)

        # 2. Causal control: reader drains promptly -> 0 stall warnings
        handler.messages.clear()
        mq2 = shm_broadcast.MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2)
        reader2 = shm_broadcast.MessageQueue.create_from_handle(mq2.export_handle(), rank=0)
        try:
            for step in range(4):
                mq2.enqueue({"step": step}, timeout=0.5)
                _ = reader2.dequeue(timeout=0.5)
        finally:
            try:
                reader2.buffer.close()
                mq2.buffer.close()
            except Exception:
                pass

        control_warns = [m for m in handler.messages if "shared memory broadcast" in m.lower() or "ring" in m.lower()]
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    confirmed = len(trigger_warns) >= 1 and not has_rank_diag and len(control_warns) == 0
    detail = (
        f"blocked-reader emitted {len(trigger_warns)} generic ring-buffer warning(s) "
        f"(rank_diagnostic_present={has_rank_diag}); "
        f"drained control emitted {len(control_warns)} warning(s)"
    )
    return {
        "status": "CONFIRMED" if confirmed else "NOT_TRIGGERED",
        "detail": detail,
        "entry": ENTRY,
        "observed": {
            "trigger_warning_count": len(trigger_warns),
            "sample_warning": trigger_warns[0][:160] if trigger_warns else None,
            "has_rank_diagnostic": has_rank_diag,
            "control_warning_count": len(control_warns),
        },
        "expected": "rank-identifying diagnostic on ring-buffer stall, or zero warnings when drained",
    }


def run_e2e(phase: str = "before_fix") -> dict:
    return run_probe(phase)


if __name__ == "__main__":
    result = run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    raise SystemExit(0 if result["status"] == "CONFIRMED" else 1)
