"""A per-client limit on how many requests a route takes a minute.

Used on the routes that can cost money on a public demo: a message can start several model
calls, starting a conversation calls the store, and ending one runs the memory extraction.
Each route gets its own limiter. The counts live in this process: the API runs as one
uvicorn worker, and a restart starting every count again is acceptable for a demo. No
dependency is needed for a fixed window.

Fixed rather than sliding: the windows are aligned to the clock, so a client can send up to
twice the limit across a window's edge. That is simple to explain and still caps the cost.
"""

import math
import threading
import time
from collections.abc import Callable
from typing import Final

RATE_LIMITED_MESSAGE: Final = "Too many requests. Please wait a minute and try again."


class RateLimited(Exception):  # noqa: N818 (the plan fixes the name)
    """The key used up this window's allowance."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("too many requests in this window")
        self.retry_after_seconds = retry_after_seconds


class FixedWindowLimiter:
    """Allows `limit` hits per key in each window of `window_seconds`.

    Windows start at whole multiples of the window on `clock`. When a new window starts,
    every count is dropped at once, so memory stays bounded by the keys of one window.
    """

    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.clock = clock
        self._window_start = -math.inf
        self._counts: dict[str, int] = {}
        # Routes run in a thread pool, so two requests can hit at the same moment.
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        """Count one hit for `key`; raises RateLimited when it is over the limit."""
        with self._lock:
            # Read under the lock, so a thread holding an older time cannot move the window
            # back and wipe the new window's counts.
            now = self.clock()
            window_start = math.floor(now / self.window_seconds) * self.window_seconds
            if window_start != self._window_start:
                self._window_start = window_start
                self._counts.clear()
            count = self._counts.get(key, 0)
            if count >= self.limit:
                # Rounded up and at least 1, so a client that waits that long is let in.
                left = window_start + self.window_seconds - now
                raise RateLimited(max(math.ceil(left), 1))
            self._counts[key] = count + 1
