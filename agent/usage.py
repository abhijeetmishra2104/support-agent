"""What the staff usage summary counts: the requests the agent refused, per UTC day.

Rate-limit (429) and spending-limit (503 demo_paused) refusals are answered before anything
is saved, so no table records them. They are counted here, in the process: cheap, no new
table or migration, and the price is that the counts start again from zero when the agent
restarts, which the summary says next to them.
"""

import threading
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Final, Literal

REFUSAL_COUNTS_NOTE: Final = (
    "Refused requests are counted in memory and start again from zero when the agent restarts."
)
RefusalKind = Literal["rate_limit", "spending_limit"]
# Today and the 7 days before: the summary's longest window is today and the 6 before, so
# one spare day; anything older is dropped to keep memory bounded.
KEPT_DAYS: Final = 8


def _utc_date(moment: datetime) -> date:
    return moment.astimezone(UTC).date()


class RefusalCounters:
    """Refusals per kind and UTC date. Safe to count from the API's worker threads."""

    def __init__(self, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._days: dict[date, Counter[RefusalKind]] = {}
        self.started_at = clock()

    def count(self, kind: RefusalKind) -> None:
        today = _utc_date(self._clock())
        with self._lock:
            self._days.setdefault(today, Counter())[kind] += 1
            oldest_kept = today - timedelta(days=KEPT_DAYS - 1)
            for day in [day for day in self._days if day < oldest_kept]:
                del self._days[day]

    def since(self, kind: RefusalKind, start: datetime) -> int:
        """Refusals of `kind` on the UTC date of `start` and every date after it."""
        first = _utc_date(start)
        with self._lock:
            return sum(counts[kind] for day, counts in self._days.items() if day >= first)
