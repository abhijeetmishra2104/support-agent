"""The one door to the embedding model, so the provider can be swapped in one place.

`Embedder` wraps any `agent.llm.EmbeddingClient` (OpenAI, Ollama or a test fake), retries
through `embed_with_retries`, and checks that every answer has one vector per text and that
each vector has exactly `EMBEDDING_DIMENSIONS` numbers: the `memories.embedding` column is
`vector(768)`, and a vector of any other size is refused rather than padded or cut.
"""

import logging
import time
from collections.abc import Callable, Sequence

from agent.llm import (
    MAX_ATTEMPTS,
    EmbeddingClient,
    EmbeddingResponse,
    ModelCallRecord,
    ModelUnavailable,
    embed_with_retries,
)

logger = logging.getLogger(__name__)

# Fixed by the column type; another size needs a migration.
EMBEDDING_DIMENSIONS = 768
# Small batches keep one request well under the provider's limits; memory texts are short
# and a conversation yields at most five of them.
MAX_BATCH = 16


class EmbeddingFailed(Exception):  # noqa: N818 (the plan fixes the name)
    """No usable vectors. `args[0]` is a reason code, never the text that was embedded."""


class Embedder:
    def __init__(self, client: EmbeddingClient) -> None:
        self._client = client

    @property
    def model(self) -> str:
        return self._client.model

    def embed(
        self,
        texts: Sequence[str],
        on_call: Callable[[ModelCallRecord], None],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        *,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> list[list[float]]:
        """One vector per text, in order. Every attempt is passed to `on_call`; each batch
        is tried at most `max_attempts` times (agent.llm keeps it within 1..MAX_ATTEMPTS).

        Raises EmbeddingFailed when the model is unavailable, the client fails in any
        other way ("unexpected"), or its answer has the wrong shape. Empty texts are
        refused before any call: providers reject them.
        """
        if any(not text.strip() for text in texts):
            raise EmbeddingFailed("empty_text")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            batch = texts[start : start + MAX_BATCH]
            vectors.extend(self._embed_batch(batch, on_call, sleep, clock, max_attempts))
        return vectors

    def _embed_batch(
        self,
        texts: Sequence[str],
        on_call: Callable[[ModelCallRecord], None],
        sleep: Callable[[float], None],
        clock: Callable[[], float],
        max_attempts: int,
    ) -> list[list[float]]:
        try:
            response = embed_with_retries(
                self._client, texts, on_call, sleep, clock, max_attempts=max_attempts
            )
        except ModelUnavailable as error:
            # The reason is the error class name chosen in agent.llm, never request text.
            raise EmbeddingFailed("unavailable") from error
        except Exception as error:
            # A client bug or an error type nobody planned for. Memory is optional, so it
            # counts as unavailable and the turn still answers. Only the class name is
            # logged, and the error is not chained: its message may hold request details.
            logger.error("embedding failed unexpectedly error=%s", type(error).__name__)
            raise EmbeddingFailed("unexpected") from None
        _check_shape(response, expected_count=len(texts))
        return response.vectors


def _check_shape(response: EmbeddingResponse, *, expected_count: int) -> None:
    if len(response.vectors) != expected_count:
        logger.error(
            "embedding count mismatch expected=%d actual=%d",
            expected_count,
            len(response.vectors),
        )
        raise EmbeddingFailed("count_mismatch")
    for vector in response.vectors:
        if len(vector) != EMBEDDING_DIMENSIONS:
            # A model that ignores `dimensions` lands here; only the sizes are logged.
            logger.error(
                "embedding dimension mismatch expected=%d actual=%d",
                EMBEDDING_DIMENSIONS,
                len(vector),
            )
            raise EmbeddingFailed("dimension_mismatch")
