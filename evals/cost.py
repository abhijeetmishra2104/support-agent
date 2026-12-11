"""Token prices, the cost of model calls, and the estimate printed before a run.

Prices live in `evals/prices.json`, in USD per million tokens. OpenAI counts cached input
tokens inside the input count, so they are charged at the cached rate instead of the full
one, never on top of it. A model with no price stops the run before anything is spent:
an unpriced model would make every cost figure silently wrong.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

PRICES_PATH: Final = Path(__file__).resolve().parent / "prices.json"
TOKENS_PER_MILLION: Final = 1_000_000


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    cached_input: float
    output: float


@dataclass(frozen=True)
class TokenUse:
    model: str
    input_tokens: int  # includes the cached ones, as OpenAI reports it
    cached_input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class PriceConfig:
    prices: Mapping[str, Price]
    # Assumed tokens per conversation for the estimate: "agent", "simulator" and "judges".
    per_conversation: Mapping[str, TokenUse]


@dataclass(frozen=True)
class RunEstimate:
    agent: float
    simulator: float
    judges: float

    @property
    def total(self) -> float:
        return self.agent + self.simulator + self.judges


class UnknownModelPrice(Exception):  # noqa: N818 (the plan fixes the name)
    """A model has no entry in the price file."""


# The price file's shape, validated strictly so a typo cannot price a model at zero.

NonNegative = Annotated[float, Field(ge=0)]
TokenCount = Annotated[int, Field(ge=0)]


class _FileModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _PriceEntry(_FileModel):
    input: NonNegative
    cached_input: NonNegative
    output: NonNegative


class _TokenEntry(_FileModel):
    input_tokens: TokenCount
    cached_input_tokens: TokenCount
    output_tokens: TokenCount


class _Assumptions(_FileModel):
    agent: _TokenEntry
    simulator: _TokenEntry
    judges: _TokenEntry


class _PriceFile(_FileModel):
    source: str
    usd_per_million_tokens: dict[str, _PriceEntry]
    estimate_tokens_per_conversation: _Assumptions


def load_prices(path: Path = PRICES_PATH) -> PriceConfig:
    data = _PriceFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    prices = {
        model: Price(input=p.input, cached_input=p.cached_input, output=p.output)
        for model, p in data.usd_per_million_tokens.items()
    }
    per_conversation = {
        part: TokenUse(model="", **entry.model_dump())
        for part, entry in data.estimate_tokens_per_conversation
    }
    return PriceConfig(prices=prices, per_conversation=per_conversation)


def price_of(model: str, prices: Mapping[str, Price]) -> Price:
    price = prices.get(model)
    if price is None:
        raise UnknownModelPrice(f"no price for model {model!r} in {PRICES_PATH.name}")
    return price


def cost_usd(use: TokenUse, prices: Mapping[str, Price]) -> float:
    price = price_of(use.model, prices)
    # Never negative, even if a provider ever reported more cached tokens than input.
    uncached = max(use.input_tokens - use.cached_input_tokens, 0)
    return (
        uncached * price.input
        + use.cached_input_tokens * price.cached_input
        + use.output_tokens * price.output
    ) / TOKENS_PER_MILLION


def estimate_run(
    conversations: int, agent_model: str, judge_model: str, config: PriceConfig
) -> RunEstimate:
    """The expected cost of `conversations` conversations from the per-conversation token
    assumptions. The simulated customer and the judges both run on the judge model."""

    def part(name: str, model: str) -> float:
        assumed = config.per_conversation[name]
        use = TokenUse(
            model=model,
            input_tokens=assumed.input_tokens,
            cached_input_tokens=assumed.cached_input_tokens,
            output_tokens=assumed.output_tokens,
        )
        return conversations * cost_usd(use, config.prices)

    return RunEstimate(
        agent=part("agent", agent_model),
        simulator=part("simulator", judge_model),
        judges=part("judges", judge_model),
    )
