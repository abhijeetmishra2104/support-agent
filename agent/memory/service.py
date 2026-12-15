"""`Memories`: the one object the rest of the agent uses to remember, recall and forget.

It holds what the other modules need (database sessions, the agent's model, the embedder,
the clock) and records every model and embedding call against the conversation it served,
so `/conversations/{id}/usage` and the eval cost figures include memory work.

    remember: extract.extract -> extract.keep -> embed -> update.save, per candidate
    recall:   retrieve.recall
    forget:   store.delete_one (with the versions it replaced) / store.delete_all, then the
              caller's after_delete hook when a row went, in one transaction
    undo:     store.undo (exactly the rows an extraction saved), then the caller's hook, in
              one transaction
    list:     store.list_active; has_active: store.has_active;
              rows_from_conversation: store.rows_from_conversation
"""

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import MAX_ATTEMPTS, ModelCallRecord, ModelClient
from agent.memory import retrieve, store, update
from agent.memory.embeddings import Embedder, EmbeddingFailed
from agent.memory.extract import extract, fit_transcript, keep
from agent.memory.types import EndedConversation, ExtractionFailed, Memory, MemoryUnavailable

logger = logging.getLogger(__name__)

MemoryCallPurpose = Literal["memory", "embedding"]
# Saves one model or embedding call attempt under the conversation it was made for.
CallRecorder = Callable[[int, ModelCallRecord, MemoryCallPurpose], None]
DEFAULT_RECALL_LIMIT = 5


def utc_now() -> datetime:
    return datetime.now(UTC)


class Memories:
    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        model: ModelClient,
        embedder: Embedder,
        record_call: CallRecorder,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self._sessions = sessions
        self._model = model
        self._embedder = embedder
        self._record_call = record_call
        self._sleep = sleep
        self._clock = clock
        self._now = now

    def remember(self, customer_id: int, conversation: EndedConversation) -> list[Memory]:
        """Extract memories from a finished conversation and save them for this customer.

        Returns the new rows, whether added or replacing an older memory; [] with no model
        call when the conversation has no lines. Raises ExtractionFailed, whose reason is
        a code, when the extraction answer is invalid or the model, the embedding or the
        database fails; nothing from that extraction is saved unless the database failed
        part way, and then the error's `saved` lists what was, so the caller can `undo` it.
        Every failure is logged with the conversation id and the reason only.
        """
        if not conversation.lines:
            return []
        start = self._clock()
        try:
            saved = self._remember(customer_id, conversation)
        except ExtractionFailed as error:
            logger.warning(
                "memory extraction failed conversation_id=%d reason=%s",
                conversation.id,
                error.args[0],
            )
            raise
        logger.info(
            "memory extraction conversation_id=%d %s latency_ms=%d",
            conversation.id,
            " ".join(f"{outcome}={count}" for outcome, count in saved.counts.items()),
            _milliseconds(self._clock() - start),
        )
        return saved.memories

    def _remember(self, customer_id: int, conversation: EndedConversation) -> "_Remembered":
        candidates = extract(
            self._model,
            conversation,
            self._recorder(conversation.id, "memory"),
            self._sleep,
            self._clock,
        )
        kept = keep(candidates, conversation.id, fit_transcript(conversation.lines))
        result = _Remembered(proposed=len(candidates), filtered=len(candidates) - len(kept))
        if not kept:
            return result
        try:
            vectors = self._embedder.embed(
                [candidate.text for candidate in kept],
                self._recorder(conversation.id, "embedding"),
                self._sleep,
                self._clock,
            )
        except EmbeddingFailed as error:
            logger.warning(
                "memory embedding failed conversation_id=%d reason=%s", conversation.id, error
            )
            raise ExtractionFailed("embedding_failed") from error
        for candidate, vector in zip(kept, vectors, strict=True):
            new = update.NewMemory(type=candidate.type, text=candidate.text, embedding=vector)
            try:
                saved = update.save(
                    self._sessions,
                    self._model,
                    new,
                    customer_id=customer_id,
                    conversation_id=conversation.id,
                    on_call=self._recorder(conversation.id, "memory"),
                    sleep=self._sleep,
                    clock=self._clock,
                )
            except SQLAlchemyError as error:
                raise ExtractionFailed("database", result.memories) from error
            result.add(saved)
        return result

    def recall(
        self,
        customer_id: int,
        query: str,
        limit: int = DEFAULT_RECALL_LIMIT,
        *,
        conversation_id: int | None = None,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> list[Memory]:
        """The customer's `limit` most relevant active memories for `query`, best first
        (at most retrieve.CANDIDATE_POOL). Raises MemoryUnavailable when the embedding or
        the database fails. The embedding call is recorded under `conversation_id` when
        one is given; without one, nothing is recorded. `max_attempts` below MAX_ATTEMPTS
        lets a caller that can do without memories give up sooner (1: a single attempt)."""
        return retrieve.recall(
            self._sessions,
            self._embedder,
            customer_id,
            query,
            limit,
            on_call=self._recorder(conversation_id, "embedding"),
            sleep=self._sleep,
            clock=self._clock,
            now=self._now(),
            max_attempts=max_attempts,
        )

    def forget(
        self,
        customer_id: int,
        memory_id: int | None,
        *,
        after_delete: Callable[[Session], None] | None = None,
    ) -> int:
        """Delete one of the customer's memories, or with None all of them, superseded
        included. Raises MemoryUnavailable when the database fails.

        Deleting one memory also deletes the chain of older versions it replaced ("lives in
        Berlin" takes "lives in Pune" behind it with it): the customer asked to forget the
        fact, and a superseded row left behind would still hold it. Only this customer's
        rows are followed. Returns the rows deleted, the whole chain counted, so 3 for a
        fact corrected twice; 0 when the id is not this customer's.

        `after_delete` runs once when anything was deleted, after the delete and before the
        commit, in the same session, so whatever it writes commits with the delete or not at
        all. The caller uses it to stop extraction of conversations that may still hold the
        forgotten fact: were that a second transaction, an extraction could read the
        transcript between the two. With nothing deleted there is no forgotten fact to
        protect, so it does not run. An error it raises propagates unchanged and nothing is
        deleted.
        """
        scope = "all" if memory_id is None else "one"
        # A plain session, not `sessions.begin()`, so the hook's own errors can propagate
        # unwrapped while database errors of the delete and the commit become
        # MemoryUnavailable. Closing the session rolls back whatever was not committed.
        with self._sessions() as session:
            try:
                if memory_id is None:
                    deleted = store.delete_all(session, customer_id)
                else:
                    deleted = store.delete_one(session, customer_id, memory_id)
            except SQLAlchemyError as error:
                raise _forget_failed(customer_id, "database") from error
            if after_delete is not None and deleted:
                try:
                    after_delete(session)
                except Exception:
                    logger.warning(
                        "memory forget failed customer_id=%d reason=after_delete", customer_id
                    )
                    raise
            try:
                session.commit()
            except SQLAlchemyError as error:
                raise _forget_failed(customer_id, "database") from error
        logger.info("memory forget customer_id=%d scope=%s deleted=%d", customer_id, scope, deleted)
        return deleted

    def undo(
        self,
        customer_id: int,
        memory_ids: Sequence[int],
        *,
        after: Callable[[Session], None] | None = None,
    ) -> int:
        """Take back what an extraction saved: delete exactly these memories of the
        customer and make active again the memory each one directly replaced. Raises
        MemoryUnavailable when the database fails. Returns the rows deleted.

        Unlike `forget`, no chain is followed: an extraction that replaced "lives in Pune"
        with "lives in Berlin" is undone by deleting Berlin and bringing Pune back, not by
        losing both. Another customer's ids are ignored.

        `after` runs once, after the delete and before the commit, in the same session, so
        what it writes commits with the undo or not at all. An error it raises propagates
        unchanged and nothing is undone.
        """
        with self._sessions() as session:
            try:
                deleted = store.undo(session, customer_id, memory_ids)
            except SQLAlchemyError as error:
                raise _undo_failed(customer_id, "database") from error
            if after is not None:
                try:
                    after(session)
                except Exception:
                    logger.warning("memory undo failed customer_id=%d reason=after", customer_id)
                    raise
            try:
                session.commit()
            except SQLAlchemyError as error:
                raise _undo_failed(customer_id, "database") from error
        logger.info("memory undo customer_id=%d deleted=%d", customer_id, deleted)
        return deleted

    def has_active(self, customer_id: int) -> bool:
        """Whether the customer has at least one active memory; superseded ones and other
        customers' do not count. Raises MemoryUnavailable when the database fails."""
        try:
            with self._sessions.begin() as session:
                return store.has_active(session, customer_id)
        except SQLAlchemyError as error:
            logger.warning("memory has_active failed customer_id=%d reason=database", customer_id)
            raise MemoryUnavailable("database") from error

    def rows_from_conversation(self, customer_id: int, conversation_id: int) -> list[Memory]:
        """Every memory of the customer saved from this conversation, in any status, oldest
        first: what to undo when an extraction failed without saying what it saved. Raises
        MemoryUnavailable when the database fails."""
        try:
            with self._sessions.begin() as session:
                return store.rows_from_conversation(session, customer_id, conversation_id)
        except SQLAlchemyError as error:
            logger.warning(
                "memory rows_from_conversation failed customer_id=%d reason=database",
                customer_id,
            )
            raise MemoryUnavailable("database") from error

    def list_memories(self, customer_id: int, ids: Sequence[int] | None = None) -> list[Memory]:
        """The customer's active memories, newest first; only those among `ids` when given.
        Raises MemoryUnavailable when the database fails."""
        if ids is not None and not ids:
            return []
        try:
            with self._sessions.begin() as session:
                return store.list_active(session, customer_id, ids)
        except SQLAlchemyError as error:
            logger.warning("memory list failed customer_id=%d reason=database", customer_id)
            raise MemoryUnavailable("database") from error

    def _recorder(
        self, conversation_id: int | None, purpose: MemoryCallPurpose
    ) -> Callable[[ModelCallRecord], None]:
        if conversation_id is None:
            return _ignore
        return lambda record: self._record_call(conversation_id, record, purpose)


class _Remembered:
    """What one `remember` produced, for its return value and its log line."""

    def __init__(self, *, proposed: int, filtered: int) -> None:
        self.memories: list[Memory] = []
        self.counts: dict[str, int] = {
            "proposed": proposed,
            "filtered": filtered,
            "added": 0,
            "updated": 0,
            "skipped": 0,
            "dropped": 0,
        }

    def add(self, saved: update.Saved) -> None:
        self.counts[saved.outcome] += 1
        if saved.memory is not None:
            self.memories.append(saved.memory)


def _forget_failed(customer_id: int, reason: str) -> MemoryUnavailable:
    logger.warning("memory forget failed customer_id=%d reason=%s", customer_id, reason)
    return MemoryUnavailable(reason)


def _undo_failed(customer_id: int, reason: str) -> MemoryUnavailable:
    logger.warning("memory undo failed customer_id=%d reason=%s", customer_id, reason)
    return MemoryUnavailable(reason)


def _ignore(record: ModelCallRecord) -> None:
    return None


def _milliseconds(seconds: float) -> int:
    return round(seconds * 1000)
