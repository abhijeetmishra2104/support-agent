"""Choosing which memories matter for a conversation: relevance first, recency second.

`rank` is pure. It takes memories with their cosine distance to the query (0 is identical,
2 is opposite) and orders them by

    score = (1 - distance) + RECENCY_WEIGHT * 0.5 ** (age_days / HALF_LIFE_DAYS)

so a clearly more relevant memory always wins, and between near-equals the newer one does:
a fact the customer gave last week beats the same kind of fact from last year.

`recall` is the query around it: embed the query, take the customer's 20 nearest active
memories from the database, rank them and keep the best few.
"""

import logging
import math
from collections.abc import Callable, Sequence
from datetime import datetime

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import MAX_ATTEMPTS, ModelCallRecord
from agent.memory import store
from agent.memory.embeddings import Embedder, EmbeddingFailed
from agent.memory.types import Memory, MemoryUnavailable

logger = logging.getLogger(__name__)

RECENCY_WEIGHT = 0.2
HALF_LIFE_DAYS = 30.0
SECONDS_PER_DAY = 86_400.0
# Ranking reorders only what the vector search returns, so recency can lift a memory from
# 20th to first but never pull in one that is not among the 20 nearest.
CANDIDATE_POOL = 20
# A first message can be long; its opening carries the topic, and the embedding stays cheap.
MAX_QUERY_CHARS = 2_000


def recall(
    sessions: sessionmaker[Session],
    embedder: Embedder,
    customer_id: int,
    query: str,
    limit: int,
    *,
    on_call: Callable[[ModelCallRecord], None],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    now: datetime,
    max_attempts: int = MAX_ATTEMPTS,
) -> list[Memory]:
    """The customer's `limit` best active memories for `query`, best first. The query's
    embedding is tried at most `max_attempts` times.

    A customer with no active memory costs one cheap query and no embedding call. A blank
    query has nothing to compare, so the newest memories are returned. Raises
    MemoryUnavailable when the embedding or the database fails; the reason is logged as a
    code, never the query.
    """
    if limit < 1:
        return []
    start = clock()
    try:
        with sessions.begin() as session:
            if not store.has_active(session, customer_id):
                return []
            if not query.strip():
                return store.list_active(session, customer_id)[:limit]
        [vector] = embedder.embed(
            [query[:MAX_QUERY_CHARS]], on_call, sleep, clock, max_attempts=max_attempts
        )
        with sessions.begin() as session:
            pool = store.candidates(session, customer_id, vector, CANDIDATE_POOL)
    except EmbeddingFailed as error:
        logger.warning("memory recall failed customer_id=%d reason=%s", customer_id, error)
        raise MemoryUnavailable("embedding_failed") from error
    except SQLAlchemyError as error:
        logger.warning("memory recall failed customer_id=%d reason=database", customer_id)
        raise MemoryUnavailable("database") from error
    chosen = rank(pool, now)[:limit]
    logger.info(
        "memory recall customer_id=%d candidates=%d returned=%d latency_ms=%d",
        customer_id,
        len(pool),
        len(chosen),
        round((clock() - start) * 1000),
    )
    return chosen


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
