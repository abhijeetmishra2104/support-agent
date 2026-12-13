"""Ends conversations nobody has written to for 30 minutes, so their memories are saved
even when the customer just closes the window.

A daemon thread wakes every minute and asks the service to end up to five idle
conversations. The work itself (finding them, ending each once, extracting) is the
service's, where tests drive it directly; this file only keeps it running.
"""

import logging
import threading
from typing import Protocol

from agent.conversations import IDLE_BATCH, IDLE_MINUTES

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 60.0
# How long shutdown waits for a sweep in progress; the thread is a daemon, so the process
# can still exit if an extraction call is slow.
STOP_TIMEOUT_SECONDS = 5.0


class IdleEnder(Protocol):
    def end_idle_conversations(self, minutes: int, limit: int) -> object: ...


class IdleSweeper:
    def __init__(
        self,
        service: IdleEnder,
        *,
        interval_seconds: float = INTERVAL_SECONDS,
        idle_minutes: int = IDLE_MINUTES,
        batch: int = IDLE_BATCH,
    ) -> None:
        self._service = service
        self._interval = interval_seconds
        self._idle_minutes = idle_minutes
        self._batch = batch
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name="idle-sweeper", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread.is_alive():
            self._thread.join(STOP_TIMEOUT_SECONDS)

    def sweep(self) -> None:
        """One pass. An error is logged and never ends the thread: the next pass retries."""
        try:
            self._service.end_idle_conversations(minutes=self._idle_minutes, limit=self._batch)
        except Exception:
            logger.exception("idle sweep failed")

    def _run(self) -> None:
        # wait() returns True as soon as stop() is called, so shutdown never waits a minute.
        while not self._stopping.wait(self._interval):
            self.sweep()
