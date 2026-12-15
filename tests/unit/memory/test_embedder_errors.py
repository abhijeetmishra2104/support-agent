"""An embedding client that fails in a way nobody planned for (review fix M6).

The Embedder maps any unexpected exception from its client to EmbeddingFailed("unexpected"),
so recall becomes MemoryUnavailable and the turn is still answered. The log names the
exception class only: the exception's own message may hold request details.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from agent.llm import EmbeddingResponse
from agent.memory.embeddings import Embedder, EmbeddingFailed
from tests.agent_fakes import HashingEmbedder

SECRET_DETAIL = "internal-host-7731 said no"


class ExplodingEmbedder(HashingEmbedder):
    """A client whose embed raises an exception no client code expects."""

    def embed(self, texts: Sequence[str]) -> EmbeddingResponse:
        raise RuntimeError(SECRET_DETAIL)


def _embed(client: HashingEmbedder) -> list[list[float]]:
    return Embedder(client).embed(["The customer prefers email."], lambda _record: None)


def test_an_unexpected_client_error_becomes_embedding_failed_unexpected() -> None:
    with pytest.raises(EmbeddingFailed) as raised:
        _embed(ExplodingEmbedder())

    assert raised.value.args == ("unexpected",)


def test_the_unexpected_error_is_logged_by_class_name_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG), pytest.raises(EmbeddingFailed):
        _embed(ExplodingEmbedder())

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "RuntimeError" in logged
    assert SECRET_DETAIL not in logged
    assert all(record.exc_info is None for record in caplog.records)


def test_the_unexpected_error_does_not_carry_the_original_message() -> None:
    with pytest.raises(EmbeddingFailed) as raised:
        _embed(ExplodingEmbedder())

    assert SECRET_DETAIL not in str(raised.value)
    assert raised.value.__cause__ is None or SECRET_DETAIL not in str(raised.value.__cause__)
