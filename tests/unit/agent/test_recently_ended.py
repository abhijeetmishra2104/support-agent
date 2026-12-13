"""Review fix T9: forgetting cuts off conversations that ended within RECENTLY_ENDED, so an
extraction still running when memories are forgotten is caught. The window must outlast
the slowest extraction: every model and embedding call it can make, each tried
MAX_ATTEMPTS times for up to MODEL_TIMEOUT_SECONDS, with the backoff waits between."""

from __future__ import annotations

from agent.conversations import RECENTLY_ENDED
from agent.llm import BACKOFF_SECONDS, MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS
from agent.memory.extract import MAX_CANDIDATES

# One extraction call, one batch of embeddings, and one add/update decision per candidate.
MAX_CALLS = 1 + 1 + MAX_CANDIDATES


def _slowest_extraction_seconds() -> float:
    per_call = MAX_ATTEMPTS * MODEL_TIMEOUT_SECONDS + sum(BACKOFF_SECONDS)
    return MAX_CALLS * per_call


def test_the_cutoff_window_outlasts_the_slowest_extraction() -> None:
    assert RECENTLY_ENDED.total_seconds() >= _slowest_extraction_seconds()
