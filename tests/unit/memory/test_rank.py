"""Ranking recalled memories: similarity to the first message combined with recency.

The plan's score is `(1 - cosine distance) + 0.2 * 0.5 ** (age_days / 30)`, highest first:
similarity decides, and recency (a 30-day half-life) breaks near-ties. `rank` is pure; it
takes (memory, cosine distance) pairs and the current time.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agent.memory import Memory
from agent.memory.retrieve import rank

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def _memory(memory_id: int, days_ago: float) -> Memory:
    return Memory(
        id=memory_id,
        customer_id=1,
        type="preference",
        text=f"The customer fact number {memory_id}.",
        source_conversation_id=None,
        created_at=NOW - timedelta(days=days_ago),
        status="active",
        superseded_by=None,
    )


def _ids(ranked: list[Memory]) -> list[int]:
    return [memory.id for memory in ranked]


def test_equal_similarity_puts_the_newer_memory_first() -> None:
    older, newer = _memory(1, days_ago=90), _memory(2, days_ago=1)

    assert _ids(rank([(older, 0.3), (newer, 0.3)], NOW)) == [2, 1]


def test_a_much_more_similar_older_memory_beats_a_newer_one() -> None:
    older, newer = _memory(1, days_ago=90), _memory(2, days_ago=0)

    assert _ids(rank([(newer, 0.5), (older, 0.1)], NOW)) == [1, 2]


def test_recency_outweighs_a_small_difference_in_similarity() -> None:
    # New: 0.75 + 0.2 = 0.95. Sixty days old: 0.80 + 0.05 = 0.85.
    new, old = _memory(1, days_ago=0), _memory(2, days_ago=60)

    assert _ids(rank([(old, 0.20), (new, 0.25)], NOW)) == [1, 2]


def test_recency_weight_halves_every_thirty_days() -> None:
    # Thirty days old: 0.80 + 0.10 = 0.90. Today: 0.75 + 0.20 = 0.95. Sixty days old with
    # distance 0.05: 0.95 + 0.05 = 1.00.
    today, month, two_months = _memory(1, 0), _memory(2, 30), _memory(3, 60)

    ranked = rank([(today, 0.25), (month, 0.20), (two_months, 0.05)], NOW)

    assert _ids(ranked) == [3, 1, 2]


def test_rank_keeps_every_candidate_and_adds_none() -> None:
    candidates = [(_memory(i, days_ago=i), 0.1 * i) for i in range(1, 8)]

    ranked = rank(candidates, NOW)

    assert sorted(_ids(ranked)) == list(range(1, 8))


def test_rank_of_no_candidates_is_empty() -> None:
    assert rank([], NOW) == []


@pytest.mark.parametrize("distance", [0.0, 1.0, 2.0])
def test_rank_accepts_the_whole_cosine_distance_range(distance: float) -> None:
    memory = _memory(1, days_ago=5)

    assert rank([(memory, distance)], NOW) == [memory]
