"""Choosing which memories matter for a conversation: relevance first, recency second.

`rank` is pure. It takes memories with their cosine distance to the query (0 is identical,
2 is opposite) and orders them by

    score = (1 - distance) + RECENCY_WEIGHT * 0.5 ** (age_days / HALF_LIFE_DAYS)

so a clearly more relevant memory always wins, and between near-equals the newer one does:
a fact the customer gave last week beats the same kind of fact from last year.
"""

import math
from collections.abc import Sequence
from datetime import datetime

from agent.memory.types import Memory

RECENCY_WEIGHT = 0.2
HALF_LIFE_DAYS = 30.0
SECONDS_PER_DAY = 86_400.0


def rank(candidates: Sequence[tuple[Memory, float]], now: datetime) -> list[Memory]:
    """Every candidate, best first. Equal scores go to the newer memory, then the higher id."""
    scored = [(score(memory, distance, now), memory) for memory, distance in candidates]
    scored.sort(key=lambda pair: (pair[0], pair[1].created_at, pair[1].id), reverse=True)
    return [memory for _, memory in scored]


def score(memory: Memory, distance: float, now: datetime) -> float:
    # A clock a little behind the database must not give a "future" memory extra weight.
    age_days = max((now - memory.created_at).total_seconds() / SECONDS_PER_DAY, 0.0)
    recency = math.pow(0.5, age_days / HALF_LIFE_DAYS)
    return (1.0 - distance) + RECENCY_WEIGHT * recency
