"""What the staff usage summary counts, over a window that starts at a UTC midnight.

Conversations, the customers' messages, model calls and tickets are counted from the rows
the agent already writes, and the calls are priced exactly as the spending guard prices
them (`cost_since`), so the summary's cost and the guard's never disagree. No new table.

Rate-limit (429) and spending-limit (503 demo_paused) refusals are answered before anything
is saved, so no table records them. They are counted here, in the process: cheap, no new
table or migration, and the price is that the counts start again from zero when the agent
restarts, which the summary says next to them.

Every staff member sees the same aggregates, so each app computes the summary at most once
every USAGE_CACHE_SECONDS and serves that copy, `generated_at` included, to every request
in between: repeated reloads cost one set of queries, and refusal counts may lag by up to
that long.
"""

import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Final, Literal

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from agent.models import Conversation, ConversationTicket, Message, ModelCall
from agent.schemas import DailyLimitOut, UsageSummaryOut, UsageWindowOut
from agent.spending import Price, SpendingGuard, UnknownModelPrice, cost_since, start_of_utc_day

REFUSAL_COUNTS_NOTE: Final = (
    "Refused requests are counted in memory and start again from zero when the agent restarts."
)
RefusalKind = Literal["rate_limit", "spending_limit"]
# Today and the 7 days before: the summary's longest window is today and the 6 before, so
# one spare day; anything older is dropped to keep memory bounded.
KEPT_DAYS: Final = 8
# The longer window: today and the six days before.
WEEK_DAYS: Final = 7
# How long one computed summary is served before the next request computes it again.
USAGE_CACHE_SECONDS: Final = 15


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


class UsageSummaryCache:
    """The last summary and when it was computed, on the service's clock. Safe to share
    between the API's worker threads."""

    def __init__(self, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._summary: UsageSummaryOut | None = None
        self._computed_at: datetime | None = None

    def get(self, compute: Callable[[], UsageSummaryOut]) -> UsageSummaryOut:
        """The cached summary while it is younger than USAGE_CACHE_SECONDS, otherwise a new
        one from `compute`."""
        # Computed under the lock: requests arriving together wait for one computation
        # instead of each running the queries.
        with self._lock:
            now = self._clock()
            if (
                self._summary is not None
                and self._computed_at is not None
                and now - self._computed_at < timedelta(seconds=USAGE_CACHE_SECONDS)
            ):
                return self._summary
            self._summary = compute()
            self._computed_at = now
            return self._summary


@dataclass(frozen=True)
class WindowCounts:
    conversations_started: int
    messages: int  # the customers' messages only
    model_calls: int  # every attempt, failed ones included
    model_errors: int
    tickets_opened: int  # closed since or not


def window_counts(session: Session, since: datetime) -> WindowCounts:
    """The counts of rows created at or after `since`. No upper bound, like `cost_since`:
    the window runs until now."""
    calls = session.execute(
        select(func.count(), func.count().filter(ModelCall.status == "error")).where(
            ModelCall.created_at >= since
        )
    ).one()
    return WindowCounts(
        conversations_started=_count(session, Conversation.created_at >= since),
        messages=_count(session, Message.created_at >= since, Message.kind == "user"),
        model_calls=calls[0],
        model_errors=calls[1],
        tickets_opened=_count(session, ConversationTicket.created_at >= since),
    )


def _count(session: Session, *conditions: ColumnElement[bool]) -> int:
    count: int = session.execute(select(func.count()).where(*conditions)).scalar_one()
    return count


def window_cost(session: Session, since: datetime, prices: Mapping[str, Price]) -> float | None:
    """The window's model cost in USD, or None when a model with tokens has no price: an
    unknown cost is shown as unknown, never as a smaller number."""
    try:
        return cost_since(session, since, prices)
    except UnknownModelPrice:
        return None


def usage_summary(
    session: Session,
    now: datetime,
    prices: Mapping[str, Price],
    guard: SpendingGuard | None,
    refusals: RefusalCounters,
) -> UsageSummaryOut:
    """Today and the last 7 days, from UTC midnight. With a guard, its own price table is
    used, so today's cost is exactly the number the guard pauses on."""
    if guard is not None:
        prices = guard.prices
    today_start = start_of_utc_day(now)
    today = _window(session, today_start, prices, refusals)
    week = _window(session, today_start - timedelta(days=WEEK_DAYS - 1), prices, refusals)
    return UsageSummaryOut(
        generated_at=now,
        today=today,
        last_7_days=week,
        daily_limit=_daily_limit(guard, today.cost_usd),
        refusal_counts_since=refusals.started_at,
        refusal_counts_note=REFUSAL_COUNTS_NOTE,
    )


def _window(
    session: Session, since: datetime, prices: Mapping[str, Price], refusals: RefusalCounters
) -> UsageWindowOut:
    counts = window_counts(session, since)
    return UsageWindowOut(
        since=since,
        conversations_started=counts.conversations_started,
        messages=counts.messages,
        model_calls=counts.model_calls,
        model_errors=counts.model_errors,
        cost_usd=window_cost(session, since, prices),
        refused_rate_limit=refusals.since("rate_limit", since),
        refused_spending_limit=refusals.since("spending_limit", since),
        tickets_opened=counts.tickets_opened,
    )


def _daily_limit(guard: SpendingGuard | None, used: float | None) -> DailyLimitOut | None:
    if guard is None:
        return None
    # A $0 limit has no meaningful fraction; the panel then shows the amounts alone.
    fraction = used / guard.limit_usd if used is not None and guard.limit_usd > 0 else None
    return DailyLimitOut(
        limit_usd=guard.limit_usd,
        used_usd=used,
        used_fraction=fraction,
        # The guard's own rule: strictly over the limit, or a cost it cannot price.
        paused=used is None or used > guard.limit_usd,
    )
