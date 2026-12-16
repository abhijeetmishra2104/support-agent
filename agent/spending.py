"""The daily spending guard: pause the demo once today's model calls cost more than a limit.

Every model call the agent makes is already saved in `model_calls` with its tokens, so the
day's cost is read from there and priced with `agent/prices.json`, the same table and the
same formula as the eval runner (which the agent may not import, so this is a copy kept
equal by a test). The day is the UTC day. No new column or counter is kept: the rows are
the one record of what was spent.

It is a soft cap. The check runs before each new message and before the memory extraction
that ends a conversation (skipped while the demo is paused), so only work already under way
when the limit is reached, such as a turn, its handoff summary or an extraction that has
started, can still go past it; on a demo that is a few cents.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent.config import ConfigError
from agent.models import ModelCall

logger = logging.getLogger(__name__)

PRICES_PATH: Final = Path(__file__).resolve().parent / "prices.json"
TOKENS_PER_MILLION: Final = 1_000_000
PAUSED_MESSAGE: Final = (
    "The demo is paused for today because it reached its daily spending limit. "
    "Please try again tomorrow."
)


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    cached_input: float
    output: float


class UnknownModelPrice(Exception):  # noqa: N818 (the plan fixes the name)
    """Today's calls include a model with tokens but no entry in the price table."""


class DemoPaused(Exception):  # noqa: N818 (the plan fixes the name)
    """Today's cost is over the limit; the demo answers again at the next UTC midnight."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("the daily spending limit is reached")
        self.retry_after_seconds = retry_after_seconds


# The price file's shape, validated strictly so a typo cannot price a model at zero.

NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class _FileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _PriceEntry(_FileModel):
    input: NonNegative
    cached_input: NonNegative
    output: NonNegative


class _PriceFile(_FileModel):
    source: str
    usd_per_million_tokens: dict[str, _PriceEntry]


def load_prices(path: Path = PRICES_PATH) -> dict[str, Price]:
    """Every model's rates. Raises ConfigError when the file is missing or malformed, so
    the agent does not start with a limit it cannot enforce."""
    try:
        data = _PriceFile.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ConfigError(f"{path.name} is not a valid price table: {error}") from None
    return {
        model: Price(input=entry.input, cached_input=entry.cached_input, output=entry.output)
        for model, entry in data.usd_per_million_tokens.items()
    }


def call_cost_usd(
    price: Price, input_tokens: int, cached_input_tokens: int, output_tokens: int
) -> float:
    """The cost of a call. Cached tokens are part of the input count, as OpenAI reports
    it, and are billed at the cached rate instead of the full one, never on top of it."""
    # Never negative, even if a provider ever reported more cached tokens than input.
    uncached = max(input_tokens - cached_input_tokens, 0)
    return (
        uncached * price.input
        + cached_input_tokens * price.cached_input
        + output_tokens * price.output
    ) / TOKENS_PER_MILLION


def start_of_utc_day(now: datetime) -> datetime:
    """Midnight UTC of the UTC date `now` falls on. `now` must carry a time zone."""
    utc = _as_utc(now)
    return datetime(utc.year, utc.month, utc.day, tzinfo=UTC)


def seconds_until_next_utc_day(now: datetime) -> int:
    """Whole seconds until the next UTC midnight, rounded up and at least 1, so a client
    told to retry after that long never comes back while the old day is still on."""
    remaining = start_of_utc_day(now) + timedelta(days=1) - _as_utc(now)
    return max(math.ceil(remaining.total_seconds()), 1)


def _as_utc(moment: datetime) -> datetime:
    # A naive time would be read as the machine's local time, silently moving the day.
    if moment.tzinfo is None:
        raise ValueError("the time must carry a time zone")
    return moment.astimezone(UTC)


def cost_since(session: Session, since: datetime, prices: Mapping[str, Price]) -> float:
    """The cost of every model call recorded at or after `since`, in USD.

    Failed attempts have no token counts and cost nothing. Raises UnknownModelPrice for a
    model that used tokens but has no price: its cost cannot be known, so it must not count
    as zero.
    """
    input_tokens = func.coalesce(ModelCall.input_tokens, 0)
    cached = func.coalesce(ModelCall.cached_input_tokens, 0)
    # Clamped per row, as call_cost_usd clamps one call, before the rows are summed.
    uncached = func.greatest(input_tokens - cached, 0)
    query = (
        select(
            ModelCall.model,
            func.sum(uncached),
            func.sum(cached),
            func.sum(func.coalesce(ModelCall.output_tokens, 0)),
        )
        .where(ModelCall.created_at >= since)
        .group_by(ModelCall.model)
    )
    total = 0.0
    for model, uncached_sum, cached_sum, output_sum in session.execute(query):
        total += _model_cost(model, int(uncached_sum), int(cached_sum), int(output_sum), prices)
    return total


def _model_cost(
    model: str, uncached: int, cached: int, output: int, prices: Mapping[str, Price]
) -> float:
    price = prices.get(model)
    if price is not None:
        return call_cost_usd(price, uncached + cached, cached, output)
    if uncached + cached + output > 0:
        raise UnknownModelPrice(f"no price for model {model!r} in {PRICES_PATH.name}")
    return 0.0


@dataclass(frozen=True)
class SpendingGuard:
    """Refuses new messages and memory extraction once today's model cost is above
    `limit_usd`."""

    limit_usd: float
    prices: Mapping[str, Price]

    def check(self, session: Session, now: datetime) -> None:
        """Raises DemoPaused when today's cost is strictly above the limit, or when it
        cannot be priced. A $0 limit with free local models therefore never pauses."""
        try:
            cost = cost_since(session, start_of_utc_day(now), self.prices)
        except UnknownModelPrice:
            # Fail closed: an unpriced model could be spending anything.
            logger.exception("Pausing the demo: today's model cost cannot be priced")
            raise DemoPaused(seconds_until_next_utc_day(now)) from None
        if cost > self.limit_usd:
            logger.warning(
                "Pausing the demo: today's model cost $%.4f is over the limit $%.2f",
                cost,
                self.limit_usd,
            )
            raise DemoPaused(seconds_until_next_utc_day(now))
