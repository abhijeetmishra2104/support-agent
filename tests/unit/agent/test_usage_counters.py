"""The in-memory refusal counters behind the staff usage summary (feature 13, AC4).

`agent.usage.RefusalCounters(clock=...)` counts the requests the agent refuses, by kind
("rate_limit" for a 429 from any rate limit, "spending_limit" for a 503 while the demo is
paused), per UTC date of `clock()`. `since(kind, start)` is the total from the UTC date of
`start` up to now. The counters keep at least the last 8 days (today and the 7 before), so
the summary's 7-day window is always complete, and drop older days so memory stays bounded.
`started_at` is the clock's time when they were created: the counts live in the process and
start again from zero on a restart, which REFUSAL_COUNTS_NOTE says. Counting is safe from
many threads at once (routes run in a thread pool).

`agent.usage` is imported inside each test: it is added by this feature, and a module-level
import error would hide every other test here.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.usage import RefusalCounters

DAY = datetime(2030, 6, 15, tzinfo=UTC)
NOON = DAY + timedelta(hours=12)


class MovableClock:
    """A clock a test sets by hand."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _counters(clock: MovableClock) -> RefusalCounters:
    from agent.usage import RefusalCounters

    return RefusalCounters(clock=clock)


def test_started_at_is_the_clock_time_when_they_were_created() -> None:
    clock = MovableClock(NOON)

    counters = _counters(clock)
    clock.now = NOON + timedelta(hours=3)

    assert counters.started_at == NOON


def test_new_counters_count_zero_of_each_kind() -> None:
    counters = _counters(MovableClock(NOON))

    assert counters.since("rate_limit", DAY) == 0
    assert counters.since("spending_limit", DAY) == 0


def test_each_kind_is_counted_on_its_own() -> None:
    counters = _counters(MovableClock(NOON))

    counters.count("rate_limit")
    counters.count("rate_limit")
    counters.count("spending_limit")

    assert counters.since("rate_limit", DAY) == 2
    assert counters.since("spending_limit", DAY) == 1


def test_counts_are_kept_per_utc_day() -> None:
    clock = MovableClock(NOON)
    counters = _counters(clock)
    counters.count("rate_limit")
    counters.count("rate_limit")

    clock.now = NOON + timedelta(days=1)
    counters.count("rate_limit")

    assert counters.since("rate_limit", DAY) == 3
    assert counters.since("rate_limit", DAY + timedelta(days=1)) == 1


def test_a_count_at_the_last_second_of_a_day_belongs_to_that_day() -> None:
    clock = MovableClock(DAY + timedelta(days=1) - timedelta(seconds=1))
    counters = _counters(clock)

    counters.count("spending_limit")

    assert counters.since("spending_limit", DAY) == 1
    assert counters.since("spending_limit", DAY + timedelta(days=1)) == 0


def test_a_count_at_midnight_belongs_to_the_new_day() -> None:
    clock = MovableClock(DAY)
    counters = _counters(clock)

    counters.count("spending_limit")

    assert counters.since("spending_limit", DAY) == 1
    assert counters.since("spending_limit", DAY + timedelta(days=1)) == 0


def test_the_day_is_the_utc_day_whatever_the_clocks_time_zone() -> None:
    # 02:00 at UTC+05:00 on the 16th is 21:00 UTC on the 15th.
    plus_five = timezone(timedelta(hours=5))
    clock = MovableClock(datetime(2030, 6, 16, 2, 0, tzinfo=plus_five))
    counters = _counters(clock)

    counters.count("rate_limit")

    assert counters.since("rate_limit", DAY) == 1
    assert counters.since("rate_limit", DAY + timedelta(days=1)) == 0


def test_counts_from_six_days_ago_are_still_there_for_the_seven_day_window() -> None:
    clock = MovableClock(NOON)
    counters = _counters(clock)
    counters.count("rate_limit")

    clock.now = NOON + timedelta(days=6, hours=11)

    assert counters.since("rate_limit", DAY) == 1


def test_counts_older_than_eight_days_are_dropped() -> None:
    clock = MovableClock(NOON)
    counters = _counters(clock)
    counters.count("rate_limit")
    counters.count("spending_limit")

    clock.now = NOON + timedelta(days=9)
    counters.count("rate_limit")

    assert counters.since("rate_limit", DAY) == 1
    assert counters.since("spending_limit", DAY) == 0


def test_counting_from_many_threads_loses_nothing() -> None:
    counters = _counters(MovableClock(NOON))
    threads_count, per_thread = 8, 500
    start = threading.Barrier(threads_count)

    def hammer() -> None:
        start.wait()
        for _ in range(per_thread):
            counters.count("rate_limit")

    threads = [threading.Thread(target=hammer) for _ in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert counters.since("rate_limit", DAY) == threads_count * per_thread


def test_the_note_says_the_counts_start_again_on_a_restart() -> None:
    from agent.usage import REFUSAL_COUNTS_NOTE

    assert "restart" in REFUSAL_COUNTS_NOTE.lower()
    assert "zero" in REFUSAL_COUNTS_NOTE.lower()
