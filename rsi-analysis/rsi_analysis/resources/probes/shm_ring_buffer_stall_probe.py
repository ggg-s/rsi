"""Reusable probe: ShmRingBuffer / MessageQueue reader stall produces only generic warnings.

Drives real `vllm.distributed.device_communicators.shm_broadcast.MessageQueue`.

Why the two details below matter (both were wrong in an earlier version that produced a
FALSE refutation):

1. `shm_broadcast.py` binds the interval at **import time**
   (`VLLM_RINGBUFFER_WARNING_INTERVAL = envs.VLLM_RINGBUFFER_WARNING_INTERVAL`), so setting
   `os.environ` afterwards has no effect. The module attribute must be patched.
2. The warning is emitted from the **read** path (`acquire_read` / `dequeue`) after a reader
   waits longer than the interval. A writer that blocks on a full ring produces no such
   warning, so a reader thread must actually call `dequeue()` while nothing is available.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time

ENTRY = "vllm.distributed.device_communicators.shm_broadcast.MessageQueue.acquire_read"
WARNING_TEXT = "No available shared memory broadcast block found"


def _bootstrap_mock():
    try:
        import mock_bootstrap

        mock_bootstrap.install()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] mock_bootstrap unavailable: {exc}", file=sys.stderr)


class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001
            pass


def _stall_warnings(messages: list[str]) -> list[str]:
    needle = WARNING_TEXT.lower()
    return [m for m in messages if needle in m.lower()]


def _trigger_blocked_reader(sb) -> None:
    """Reader waits on an empty ring longer than the (patched) warning interval."""
    writer = sb.MessageQueue(
        n_reader=2, n_local_reader=1, local_reader_ranks=[1],
        max_chunk_bytes=4096, max_chunks=8,
    )
    reader = sb.MessageQueue.create_from_handle(writer.export_handle(), 1)
    stop = threading.Event()

    def _drain():
        try:
            for _ in reader.dequeue():
                if stop.is_set():
                    break
        except Exception:  # noqa: BLE001
            pass

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    time.sleep(0.8)          # >> patched interval, so the reader warns while idle
    stop.set()
    try:
        writer.enqueue(["wake"])   # unblock the generator so the thread can exit
    except Exception:  # noqa: BLE001
        pass
    thread.join(timeout=1.0)
    try:
        reader.buffer.close()
        writer.buffer.close()
    except Exception:  # noqa: BLE001
        pass


def _control_prompt_drain(sb) -> None:
    """Writer feeds and reader drains promptly -> must not warn."""
    writer = sb.MessageQueue(
        n_reader=2, n_local_reader=1, local_reader_ranks=[1],
        max_chunk_bytes=4096, max_chunks=8,
    )
    reader = sb.MessageQueue.create_from_handle(writer.export_handle(), 1)
    try:
        for step in range(4):
            writer.enqueue([f"msg-{step}"])
            for _ in reader.dequeue(timeout=1.0):
                break
    finally:
        try:
            reader.buffer.close()
            writer.buffer.close()
        except Exception:  # noqa: BLE001
            pass


def run_probe(phase: str = "before_fix") -> dict:
    _bootstrap_mock()

    from vllm.distributed.device_communicators import shm_broadcast as sb

    old_interval = getattr(sb, "VLLM_RINGBUFFER_WARNING_INTERVAL", None)
    try:
        sb.VLLM_RINGBUFFER_WARNING_INTERVAL = 0.05
    except Exception:  # noqa: BLE001
        pass

    logger = logging.getLogger(sb.__name__)
    handler = _Collector()
    logger.addHandler(handler)
    old_level, old_disabled = logger.level, logger.disabled
    logger.setLevel(logging.DEBUG)
    logger.disabled = False

    try:
        messages: list[str] = []
        handler.messages = messages
        _trigger_blocked_reader(sb)
        trigger_warns = _stall_warnings(messages)
        has_rank_diag = any(
            ("rank" in m.lower() or "pid" in m.lower()) for m in trigger_warns
        )

        handler.messages = []
        _control_prompt_drain(sb)
        control_warns = _stall_warnings(handler.messages)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.disabled = old_disabled
        if old_interval is not None:
            try:
                sb.VLLM_RINGBUFFER_WARNING_INTERVAL = old_interval
            except Exception:  # noqa: BLE001
                pass

    confirmed = len(trigger_warns) >= 1 and not has_rank_diag and len(control_warns) == 0
    detail = (
        f"blocked reader emitted {len(trigger_warns)} generic ring-buffer warning(s) "
        f"(rank_diagnostic_present={has_rank_diag}); "
        f"prompt-drain control emitted {len(control_warns)} warning(s)"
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
