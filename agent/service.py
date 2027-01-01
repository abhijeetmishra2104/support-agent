"""The agent service: what the API and the terminal chat both call.

It ties the pieces together for one request: the conversation's history from the database,
the session customer for the tools, today's instructions, a recorder that saves the turn,
and the conversation's handoff to a person. Everything it needs is passed in, so tests swap
the model, store, sleep and clock.

Whether a person closed the conversation's ticket is asked of the store at the start of
each turn and on each transcript read, and only while a ticket is open.

Memory: on a conversation's first message the customer's best saved notes are chosen once
and their ids stored (a recall that fails is tried again on the next turn); every turn then
sends those that still exist as a marked block ahead of the conversation, and offers
search_memory whenever the customer has notes as the turn starts. Ending a conversation
(on request or after 30 idle minutes) extracts new notes from it, unless the day's model
cost is over the spending limit. A memory-off conversation (an eval-only mode) does none
of this, and its instructions leave out the policy's memory bullets. This is the only module
that calls the memory system; a few others import plain types from it (a transcript line,
a note type, the unavailable error), and the policy, the tools and the loop never import
it at all.
"""

import heapq
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, cast

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent.auth import Account, Role
from agent.config import AgentSettings, ConfigError
from agent.conversations import (
    IDLE_BATCH,
    IDLE_MINUTES,
    ConversationEnded,
    ConversationNotFound,
    DbTurnRecorder,
    EndReason,
    create_conversation,
    cut_off_conversation,
    earlier_customer_texts,
    get_conversation,
    idle_conversation_ids,
    list_transcript,
    load_history,
    load_recent_history,
    mark_ended,
    memory_cutoff,
    owned_conversation_ids,
    set_context_memory_ids,
    set_memory_cutoff,
    transcript_lines,
    usage_by_model,
)
from agent.db import make_engine, make_sessionmaker
from agent.handoff import ConversationHandoff
from agent.llm import (
    MAX_ATTEMPTS,
    ModelCallRecord,
    ModelClient,
    make_openai_embedding_client,
    make_openai_model_client,
)
from agent.loop import TurnEvent, run_turn
from agent.memory import (
    EMBEDDING_DIMENSIONS,
    CallRecorder,
    Embedder,
    EndedConversation,
    ExtractionFailed,
    Memories,
    Memory,
    MemoryUnavailable,
    TranscriptLine,
)
from agent.memory.extract import fit_transcript
from agent.memory.types import Speaker
from agent.models import Conversation
from agent.prompts import PastConversation, build_instructions, history_block, memory_block
from agent.schemas import MemoryMode, TranscriptOut, UsageOut, UsageSummaryOut
from agent.spending import DemoPaused, Price, SpendingGuard, load_prices
from agent.tools import tool_definitions
from agent.tools.base import (
    NO_MEMORY,
    MemoryNote,
    MemoryUnavailableError,
    ToolContext,
    no_earlier_texts,
    utc_now,
)
from agent.tools.memory import FORGET_MEMORY, MAX_SEARCH_NOTES, SEARCH_MEMORY
from agent.tools.schemas import AccountView, OrderSummaryView
from agent.tools.store_client import (
    StoreClient,
    StoreConflict,
    StoreNotFound,
    make_store_client,
)
from agent.usage import RefusalCounters, usage_summary

logger = logging.getLogger(__name__)

# How many saved notes go into the block at the start of a conversation.
CONTEXT_MEMORY_LIMIT = 5

Extraction = Literal["ok", "failed", "skipped"]


class CustomerNotFound(Exception):  # noqa: N818 (the plan fixes the name)
    pass


class MemoryNotFound(Exception):  # noqa: N818 (the plan fixes the name)
    """No memory with that id belongs to the customer: missing, or someone else's."""


class InvalidCredentials(Exception):  # noqa: N818 (named like the other service errors)
    """The email or the password is wrong, or the account has no password: the store does
    not say which, and neither does the answer."""


class TicketNotFound(Exception):  # noqa: N818
    pass


class TicketClosed(Exception):  # noqa: N818
    """A reply to a closed ticket."""


class TicketFull(Exception):  # noqa: N818
    """A reply to a ticket that already has as many replies as the store keeps."""


class EvalModeDisabled(Exception):  # noqa: N818 (named like the other service errors)
    """A conversation asked for an eval-only mode (full history or memory off) while eval
    modes are off."""


@dataclass(frozen=True)
class EndResult:
    conversation_id: int
    ended_at: datetime
    # The reason the conversation really ended with, which for an already ended one may
    # differ from the one asked for now.
    reason: str
    already_ended: bool
    extraction: Extraction
    memories: list[Memory]


# Which memory tools a turn offers, with the instructions to match: both when the customer
# has notes as the turn starts, only forget_memory when they have none (so a customer can
# still ask to forget what they say now), neither when memory is off or the conversation
# replays full history.
MemoryOffer = Literal["none", "forget", "notes"]
_LEFT_OUT: dict[MemoryOffer, frozenset[str]] = {
    "none": frozenset({SEARCH_MEMORY.name, FORGET_MEMORY.name}),
    "forget": frozenset({SEARCH_MEMORY.name}),
    "notes": frozenset(),
}


@dataclass(frozen=True)
class TurnContext:
    """What a turn sends ahead of the conversation, the notes among it, and its tools."""

    items: list[dict[str, Any]]
    notes: list[MemoryNote]
    offer: MemoryOffer


def _utc_today() -> date:
    return datetime.now(UTC).date()


def _note(memory: Memory) -> MemoryNote:
    return MemoryNote(
        id=memory.id, type=memory.type, text=memory.text, created_at=memory.created_at
    )


@dataclass
class SessionMemory:
    """The memory tools' view of one conversation's customer, for one turn.

    The customer and conversation come from the stored conversation, never from the model,
    so a tool call cannot name another customer. `forgot` records that the turn asked to
    forget, whatever was deleted and even if the forget failed, so the service can cut the
    conversation off after it.
    """

    memories: Memories
    sessions: sessionmaker[Session]
    customer_id: int
    conversation_id: int
    forgot: bool = False

    def search(self, query: str) -> list[MemoryNote]:
        try:
            found = self.memories.recall(
                self.customer_id, query, MAX_SEARCH_NOTES, conversation_id=self.conversation_id
            )
        except MemoryUnavailable as error:
            raise MemoryUnavailableError() from error
        return [_note(memory) for memory in found]

    def forget(self, memory_id: int | None) -> int:
        # Set before the call: the request alone names the fact, so a forget that fails
        # still keeps this turn out of extraction.
        self.forgot = True
        try:
            # Also cuts off this conversation, which is open, at once rather than only once
            # the turn ends: the customer may have said the fact here.
            return forget_memories(self.memories, self.sessions, self.customer_id, memory_id)
        except MemoryUnavailable as error:
            raise MemoryUnavailableError() from error


@dataclass
class AgentService:
    sessions: sessionmaker[Session]
    model: ModelClient
    store: StoreClient
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.perf_counter
    today: Callable[[], date] = field(default=_utc_today)
    # The clock the tools' policy checks read, such as the 30-day refund window.
    now: Callable[[], datetime] = field(default=utc_now)
    # None turns memory off: no notes are recalled, searched or extracted.
    memories: Memories | None = None
    # Full-history conversations replay past transcripts to the model, and memory-off ones
    # use no memory at all. They exist only for comparisons in the evals, so they are
    # refused unless this is on.
    enable_eval_modes: bool = False
    # None turns the daily spending limit off. Its day is the UTC day of `now`.
    spending: SpendingGuard | None = None
    # Every model's rates, for the staff usage summary's cost when there is no spending
    # guard (with one, the guard's own table is used).
    prices: Mapping[str, Price] = field(default_factory=dict)
    # The model's context size in tokens: turn and handoff summary requests that would not
    # fit leave out their oldest parts. 0 (the default) sends every request whole; the real
    # service takes MODEL_CONTEXT_TOKENS.
    context_tokens: int = 0

    def start_conversation(
        self,
        customer_id: int,
        memory_mode: MemoryMode = "memories",
        history_conversation_ids: Sequence[int] = (),
    ) -> Conversation:
        """Start a conversation for a customer the store knows.

        In full-history mode, `history_conversation_ids` names the earlier conversations to
        replay; each must be this customer's, or nothing is started. With memory off, nothing
        from the past is used: no notes, no memory tools, no memory policy, no extraction.

        Raises EvalModeDisabled for any mode but memories while eval modes are off,
        CustomerNotFound, ConversationNotFound for a history id that is not this customer's,
        or StoreUnavailable when the store cannot say.
        """
        # First, so a refused mode reveals nothing about which customers or ids exist.
        if memory_mode != "memories" and not self.enable_eval_modes:
            raise EvalModeDisabled()
        try:
            self.store.get_customer(customer_id)
        except StoreNotFound:
            raise CustomerNotFound() from None
        with self.sessions.begin() as session:
            requested = list(dict.fromkeys(history_conversation_ids))
            owned = owned_conversation_ids(session, customer_id, requested)
            if len(owned) != len(requested):
                # The same answer for another customer's and a missing conversation, so the
                # response cannot tell which ids exist.
                raise ConversationNotFound()
            return create_conversation(
                session, customer_id, memory_mode=memory_mode, history_conversation_ids=owned
            )

    def sign_in(self, role: Role, email: str, password: str) -> Account:
        """The account these credentials belong to, checked by the store. Raises
        InvalidCredentials, the same for a wrong email as for a wrong password, or
        StoreUnavailable."""
        account: AccountView | None
        if role == "customer":
            account = self.store.verify_customer(email, password)
        else:
            account = self.store.verify_staff(email, password)
        if account is None:
            raise InvalidCredentials()
        return Account(id=account.id, name=account.name, role=account.role)

    def list_orders(self, customer_id: int) -> list[OrderSummaryView]:
        """The customer's orders, as the store lists them. Raises CustomerNotFound when the
        store no longer has the customer (a session outlives a reseed), or StoreUnavailable.
        """
        try:
            return self.store.list_orders(customer_id)
        except StoreNotFound:
            # The same answer as another customer's id, so neither case shows through.
            raise CustomerNotFound() from None

    # The human console. Its routes check for a staff session before calling these; the
    # store's ticket JSON is passed through as it is.

    def staff_tickets(self, status: Literal["open", "closed"] | None) -> list[dict[str, Any]]:
        """Every customer's tickets, newest first. Raises StoreUnavailable."""
        return self.store.list_tickets(status=status)

    def staff_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Any ticket with its transcript, replies and notes. Raises TicketNotFound."""
        try:
            return self.store.get_ticket_for_staff(ticket_id)
        except StoreNotFound:
            raise TicketNotFound() from None

    def reply_to_ticket(self, ticket_id: int, body: str) -> dict[str, Any]:
        """Add a person's reply, which the customer sees in their conversation. Raises
        TicketNotFound, TicketClosed or TicketFull."""
        try:
            return self.store.reply_to_ticket(ticket_id, body=body)
        except StoreNotFound:
            raise TicketNotFound() from None
        except StoreConflict as conflict:
            # The client lets through only ticket_closed and reply_limit here.
            if conflict.code == "reply_limit":
                raise TicketFull() from None
            raise TicketClosed() from None

    def close_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Close the ticket, which hands the conversation back to the agent. Closing a
        closed one changes nothing. Raises TicketNotFound."""
        try:
            return self.store.close_ticket(ticket_id)
        except StoreNotFound:
            raise TicketNotFound() from None

    def send_message(
        self, conversation_id: int, text: str, *, customer_id: int
    ) -> Iterator[TurnEvent]:
        """Check the conversation now, then return the turn's events to be run lazily.

        Not a generator itself, so a missing, someone else's or ended conversation raises
        here, before a streamed response has started and can no longer become a 404 or 409.
        So does a day over the spending limit (DemoPaused), before anything is saved or any
        model or store call is made.
        """
        with self.sessions() as session:
            conversation = _owned(session, conversation_id, customer_id)
        if conversation.ended_at is not None:
            raise ConversationEnded()
        if self.spending is not None:
            with self.sessions() as session:
                self.spending.check(session, self.now())
        handoff = self._handoff(conversation)
        handoff.sync()
        with self.sessions() as session:
            history = load_history(session, conversation_id)
            # Read after sync, which may just have closed the ticket.
            recent_history = load_recent_history(session, conversation_id)
        # A conversation's first turn starts with no history.
        context = self._context(conversation, text, first_turn=not history)
        memory = self._session_memory(conversation)
        events = run_turn(
            model=self.model,
            # The customer comes from the stored conversation, never from the request.
            tool_context=ToolContext(
                customer_id=conversation.customer_id,
                store=self.store,
                now=self.now,
                escalator=handoff,
                memory=memory or NO_MEMORY,
                earlier_customer_texts=self._earlier_texts(conversation),
            ),
            # A code-written line from the database's state. Human replies are not passed
            # to the model.
            instructions=build_instructions(
                self.today(),
                escalated=handoff.is_escalated(),
                with_notes=context.offer == "notes",
                memory_tools=context.offer != "none",
                memory_policy=conversation.memory_mode != "off",
            ),
            history=history,
            recent_history=recent_history,
            user_text=text,
            recorder=DbTurnRecorder(self.sessions, conversation_id),
            sleep=self.sleep,
            clock=self.clock,
            context_items=context.items,
            context_notes=context.notes,
            tools=tool_definitions(leave_out=_LEFT_OUT[context.offer]),
            context_tokens=self.context_tokens,
        )
        return events if memory is None else self._cut_off_after_forget(events, memory)

    def _cut_off_after_forget(
        self, events: Iterator[TurnEvent], memory: SessionMemory
    ) -> Iterator[TurnEvent]:
        """The turn's events; then, if the turn asked to forget, this conversation's cutoff
        moves past everything the turn saved. Neither the request nor the reply, which may
        name the forgotten fact, is extracted, even when nothing was deleted: the customer
        may have said the fact in this very conversation. Also when the turn is cut short.
        """
        try:
            yield from events
        finally:
            if memory.forgot:
                with self.sessions.begin() as session:
                    cut_off_conversation(session, memory.conversation_id)

    def end_conversation(self, conversation_id: int, *, customer_id: int) -> EndResult:
        """End the conversation at the customer's request and extract memories from it,
        once.

        Ending again reports the first end and extracts nothing. A failed extraction is
        reported as "failed"; the conversation stays ended either way. While the demo is
        paused for the spending limit it still ends, with extraction "skipped".
        Raises ConversationNotFound, also when it is not `customer_id`'s, before anything
        changes.
        """
        with self.sessions() as session:
            _owned(session, conversation_id, customer_id)
        result = self._end(conversation_id, "requested", IDLE_MINUTES)
        assert result is not None  # only an idle end can find the conversation still open
        return result

    def _end(self, conversation_id: int, reason: EndReason, idle_minutes: int) -> EndResult | None:
        """End and extract, as end_conversation; None when an idle end finds the
        conversation written to since it was found idle, so it stays open."""
        with self.sessions.begin() as session:
            ended = mark_ended(session, conversation_id, reason, idle_minutes=idle_minutes)
            if ended is None:
                return self._already_ended(session, conversation_id)
            # Nothing said before memories were last forgotten: it may repeat the facts.
            lines = transcript_lines(session, conversation_id, since=ended.memory_cutoff_at)
        # Committed before extracting: a slow or failed extraction never reopens it.
        assert ended.ended_at is not None  # set by mark_ended
        extraction: Extraction = "skipped"
        saved: list[Memory] = []
        if self.memories is not None and ended.memory_mode == "memories" and not lines:
            # Nothing left to read, so nothing could be learned: no model call is needed.
            extraction = "ok"
        elif self.memories is not None and ended.memory_mode == "memories":
            if self._paused():
                # Extraction costs model calls, so it waits on the spending limit like a
                # message; the conversation stays ended and its memories are not saved.
                logger.info("extraction skipped: demo paused conversation_id=%d", ended.id)
            else:
                extraction, saved = self._extract(self.memories, ended, lines)
        logger.info(
            "conversation ended conversation_id=%d reason=%s extraction=%s memories=%d",
            conversation_id,
            reason,
            extraction,
            len(saved),
        )
        return EndResult(
            conversation_id=conversation_id,
            ended_at=ended.ended_at,
            reason=reason,
            already_ended=False,
            extraction=extraction,
            memories=saved,
        )

    def _paused(self) -> bool:
        """Whether the spending limit pauses model calls now, unpriced cost included (the
        guard fails closed and logs why)."""
        if self.spending is None:
            return False
        try:
            with self.sessions() as session:
                self.spending.check(session, self.now())
        except DemoPaused:
            return True
        return False

    def _extract(
        self, memories: Memories, ended: Conversation, lines: list[TranscriptLine]
    ) -> tuple[Extraction, list[Memory]]:
        """Extract from the lines read at the end. If memories were forgotten while the
        extraction ran, the cutoff has moved since the lines were read, and they may hold
        the forgotten fact: what was saved, by a whole extraction or by one that failed part
        way, is taken back, a memory it replaced comes back, and nothing is reported."""
        extraction: Extraction = "ok"
        try:
            saved = memories.remember(
                ended.customer_id, EndedConversation(id=ended.id, lines=lines)
            )
        except ExtractionFailed as error:
            # Already logged by the memory module, with its reason code only. A database
            # failure part way leaves what was saved before it, checked below like the rest.
            extraction, saved = "failed", error.saved
        except Exception:
            # An error no code expects, raised unchanged once checked: it does not say what
            # was saved, so every row this conversation saved stands in for it.
            try:
                saved = memories.rows_from_conversation(ended.customer_id, ended.id)
            except MemoryUnavailable:
                # What was saved cannot be checked or taken back. The error is logged here
                # with its traceback, as the error handler would, and the end still answers.
                logger.warning(
                    "extraction failed and its memories cannot be listed conversation_id=%d",
                    ended.id,
                    exc_info=True,
                )
                return "failed", []
            self._take_back_if_overtaken(memories, ended, saved)
            raise
        taken_back = self._take_back_if_overtaken(memories, ended, saved)
        if taken_back is None:
            return extraction, saved if extraction == "ok" else []
        return ("failed" if extraction == "failed" else taken_back), []

    def _take_back_if_overtaken(
        self, memories: Memories, ended: Conversation, saved: list[Memory]
    ) -> Extraction | None:
        """Undo `saved` if memories were forgotten since the conversation ended: "skipped"
        once undone, "failed" when that cannot be done or checked, None when not overtaken."""
        if not saved:
            return None
        checked = True
        try:
            overtaken = self._overtaken(ended)
        except SQLAlchemyError:
            # Unknown, so taken back as if overtaken: losing a new memory is cheaper than
            # keeping a fact the customer asked to forget.
            logger.warning(
                "overtaken check failed conversation_id=%d; taking back what was saved",
                ended.id,
            )
            checked, overtaken = False, True
        if not overtaken:
            return None
        logger.info("extraction overtaken by a forget conversation_id=%d", ended.id)
        try:
            # Exactly these rows: following their chains, as forgetting does, would also
            # delete the memories they replaced, which the customer never asked to forget.
            memories.undo(ended.customer_id, [memory.id for memory in saved])
        except MemoryUnavailable:
            # Logged by the memory module; "failed" so the result does not claim it is gone.
            return "failed"
        return "skipped" if checked else "failed"

    def _overtaken(self, ended: Conversation) -> bool:
        """Whether memories were forgotten since the conversation ended: its cutoff moved."""
        with self.sessions() as session:
            return memory_cutoff(session, ended.id) != ended.memory_cutoff_at

    def end_idle_conversations(
        self, minutes: int = IDLE_MINUTES, limit: int = IDLE_BATCH
    ) -> list[EndResult]:
        """End up to `limit` conversations with no message for more than `minutes`, the
        longest idle first. One that fails is logged and the rest still end."""
        with self.sessions() as session:
            ids = idle_conversation_ids(session, minutes, limit)
        results: list[EndResult] = []
        for conversation_id in ids:
            try:
                result = self._end(conversation_id, "idle", minutes)
                if result is not None:
                    results.append(result)
            except Exception:
                logger.exception("idle end failed conversation_id=%d", conversation_id)
        return results

    def list_memories(self, customer_id: int) -> list[Memory]:
        """The customer's active memories, newest first. Raises MemoryUnavailable."""
        return self._require_memories().list_memories(customer_id)

    def delete_memory(self, customer_id: int, memory_id: int) -> None:
        """Delete one of the customer's memories for good. Raises MemoryNotFound when it
        is not theirs or does not exist, and MemoryUnavailable."""
        if forget_memories(self._require_memories(), self.sessions, customer_id, memory_id) == 0:
            raise MemoryNotFound()

    def delete_memories(self, customer_id: int) -> int:
        """Delete all the customer's memories, superseded ones too; how many rows went.
        Raises MemoryUnavailable."""
        return forget_memories(self._require_memories(), self.sessions, customer_id, None)

    def transcript(self, conversation_id: int, *, customer_id: int) -> TranscriptOut:
        """The conversation with human replies merged in by time, agent steps first on a tie.

        If the store cannot be read, the agent's own steps are still returned, marked as
        possibly missing human replies. Raises ConversationNotFound, also when it is not
        `customer_id`'s.
        """
        with self.sessions() as session:
            conversation = _owned(session, conversation_id, customer_id)
            messages = list_transcript(session, conversation_id)
        handoff = self._handoff(conversation)
        handoff.sync()
        replies, complete = handoff.human_replies()
        replies.sort(key=lambda entry: entry.created_at)
        ticket_id = handoff.open_ticket_id()
        return TranscriptOut(
            id=conversation.id,
            customer_id=conversation.customer_id,
            created_at=conversation.created_at,
            status="escalated" if ticket_id is not None else "open",
            ticket_id=ticket_id,
            human_replies_complete=complete,
            # merge keeps each list's order and takes from the first list on a tie.
            messages=list(heapq.merge(messages, replies, key=lambda entry: entry.created_at)),
        )

    def usage(self, conversation_id: int, *, customer_id: int) -> UsageOut:
        """Tokens, attempts and latency per model, for cost reports. No message content.
        Raises ConversationNotFound, also when it is not `customer_id`'s."""
        with self.sessions() as session:
            _owned(session, conversation_id, customer_id)
            return UsageOut(
                conversation_id=conversation_id,
                models=usage_by_model(session, conversation_id),
            )

    def usage_summary(self, refusals: RefusalCounters) -> UsageSummaryOut:
        """Counts and cost for today and the last 7 days, for staff. Aggregates only."""
        with self.sessions() as session:
            return usage_summary(session, self.now(), self.prices, self.spending, refusals)

    def _already_ended(self, session: Session, conversation_id: int) -> EndResult | None:
        conversation = get_conversation(session, conversation_id)
        if conversation is None:
            raise ConversationNotFound()
        if conversation.ended_at is None:
            return None  # an idle end that found it active again
        assert conversation.end_reason is not None
        return EndResult(
            conversation_id=conversation_id,
            ended_at=conversation.ended_at,
            reason=conversation.end_reason,
            already_ended=True,
            extraction="skipped",
            memories=[],
        )

    def _context(self, conversation: Conversation, text: str, *, first_turn: bool) -> TurnContext:
        """The items to send ahead of the conversation this turn, the notes among them, and
        which memory tools to offer.

        Nothing at all when there is nothing to show, so the model input is exactly what it
        was before memory existed.
        """
        if conversation.memory_mode == "full_history":
            return TurnContext(self._history_items(conversation), [], "none")
        # Before any memory call, so a memory-off turn never recalls or chooses notes and its
        # context_memory_ids stay NULL.
        if conversation.memory_mode == "off" or self.memories is None:
            return TurnContext([], [], "none")
        has_notes = self._has_notes(self.memories, conversation)
        chosen_ids = conversation.context_memory_ids
        if chosen_ids is None:
            notes = self._choose_notes(self.memories, conversation, text, has_notes, first_turn)
        else:
            notes = self._still_active(self.memories, conversation, chosen_ids)
        # Decided afresh each turn, so the turn never claims there are no notes when there
        # are: one saved since the first turn, or one recall could not read, still brings
        # search_memory and the section. The block itself stays as the first turn chose it.
        offer: MemoryOffer = "notes" if has_notes or notes else "forget"
        return TurnContext([memory_block(notes)] if notes else [], notes, offer)

    def _has_notes(self, memories: Memories, conversation: Conversation) -> bool:
        """Whether the customer has an active memory as this turn starts."""
        try:
            return memories.has_active(conversation.customer_id)
        except MemoryUnavailable:
            # Unknown, so the turn must not say there are none: search_memory is offered,
            # and reports memory as unavailable if it still is.
            logger.warning(
                "memory check unavailable conversation_id=%d; offering search_memory",
                conversation.id,
            )
            return True

    def _still_active(
        self, memories: Memories, conversation: Conversation, chosen_ids: Sequence[int]
    ) -> list[MemoryNote]:
        if not chosen_ids:
            return []
        try:
            still_active = memories.list_memories(conversation.customer_id, chosen_ids)
        except MemoryUnavailable:
            logger.warning(
                "memory block unavailable conversation_id=%d; answering without it",
                conversation.id,
            )
            return []
        # Kept in the order first chosen, so the block reads the same on every turn; a
        # note deleted or replaced since then drops out.
        position = {memory_id: index for index, memory_id in enumerate(chosen_ids)}
        still_active.sort(key=lambda memory: position[memory.id])
        return [_note(memory) for memory in still_active]

    def _choose_notes(
        self,
        memories: Memories,
        conversation: Conversation,
        text: str,
        has_notes: bool,
        first_turn: bool,
    ) -> list[MemoryNote]:
        """Recall on the conversation's first message and store the choice, which later
        turns keep. Without notes there is nothing to recall: the empty choice is stored
        with no embedding call. A failed recall stores nothing, so the next turn tries again,
        with a single attempt: the embedding service was just failing, and the customer
        should not wait through the retries and their pauses on every turn until it is back.
        """
        chosen: list[Memory] = []
        if has_notes:
            try:
                chosen = memories.recall(
                    conversation.customer_id,
                    text,
                    CONTEXT_MEMORY_LIMIT,
                    conversation_id=conversation.id,
                    max_attempts=MAX_ATTEMPTS if first_turn else 1,
                )
            except MemoryUnavailable:
                logger.warning(
                    "memory recall unavailable conversation_id=%d; trying again next turn",
                    conversation.id,
                )
                return []
        with self.sessions.begin() as session:
            set_context_memory_ids(session, conversation.id, [memory.id for memory in chosen])
        return [_note(memory) for memory in chosen]

    def _history_items(self, conversation: Conversation) -> list[dict[str, Any]]:
        if not conversation.history_conversation_ids:
            return []
        with self.sessions() as session:
            # Checked again here: the ids were checked when the conversation started, and
            # the customer filter keeps it that way whatever happens to the row later.
            owned = owned_conversation_ids(
                session, conversation.customer_id, conversation.history_conversation_ids
            )
            past = [
                PastConversation(
                    conversation_id=past_id,
                    started_at=_started_at(session, past_id),
                    lines=fit_history(transcript_lines(session, past_id)),
                )
                for past_id in owned
            ]
        return [history_block(past)] if past else []

    def _session_memory(self, conversation: Conversation) -> SessionMemory | None:
        # A full-history or memory-off conversation is a "no memory" side of a comparison,
        # so a memory tool called anyway reports memory as unavailable (NO_MEMORY).
        if self.memories is None or conversation.memory_mode != "memories":
            return None
        return SessionMemory(
            self.memories, self.sessions, conversation.customer_id, conversation.id
        )

    def _earlier_texts(self, conversation: Conversation) -> Callable[[], Sequence[str]]:
        """Reads what the conversation's customer typed in earlier conversations, for the
        address tool. A memory-off conversation uses nothing from the past, so it gets none."""
        if conversation.memory_mode == "off":
            return no_earlier_texts

        def read() -> Sequence[str]:
            with self.sessions() as session:
                return earlier_customer_texts(session, conversation.customer_id, conversation.id)

        return read

    def _require_memories(self) -> Memories:
        if self.memories is None:
            raise MemoryUnavailable("memory is off")
        return self.memories

    def _handoff(self, conversation: Conversation) -> ConversationHandoff:
        return ConversationHandoff(
            sessions=self.sessions,
            conversation_id=conversation.id,
            customer_id=conversation.customer_id,
            store=self.store,
            model=self.model,
            sleep=self.sleep,
            clock=self.clock,
            context_tokens=self.context_tokens,
        )


def _owned(session: Session, conversation_id: int, customer_id: int) -> Conversation:
    """The conversation, if it is `customer_id`'s. Another customer's raises
    ConversationNotFound exactly as a missing one does, so the answer does not reveal that
    it exists."""
    conversation = get_conversation(session, conversation_id)
    if conversation is None or conversation.customer_id != customer_id:
        raise ConversationNotFound()
    return conversation


def forget_memories(
    memories: Memories,
    sessions: sessionmaker[Session],
    customer_id: int,
    memory_id: int | None,
) -> int:
    """Delete one memory (with the older versions it replaced) or, for None, all of them;
    how many rows went. Raises MemoryUnavailable, or the database error of the cutoff.

    The customer's open and recently ended conversations get a memory cutoff, so ending one
    later does not extract the forgotten facts again from what was said before, and an
    extraction already running drops what it saved. When rows go, the cutoff is written in
    the delete's transaction, and if it cannot be, nothing is deleted. When none go, it is
    written all the same: the customer may have said the fact in a conversation whose
    extraction has not saved it yet. The tool and both delete routes come through here, so
    none can skip it.
    """
    deleted = memories.forget(
        customer_id, memory_id, after_delete=lambda session: set_memory_cutoff(session, customer_id)
    )
    if deleted == 0:
        with sessions.begin() as session:
            set_memory_cutoff(session, customer_id)
    return deleted


def fit_history(lines: Sequence[TranscriptLine]) -> list[TranscriptLine]:
    """A past conversation's lines as replayed: redacted and cut exactly as memory
    extraction reads them, by the same function, so the full-history side of the comparison
    never sees more than the memory side did and the two budgets cannot drift apart."""
    return [
        # fit_transcript copies each speaker from a TranscriptLine, so the cast holds.
        TranscriptLine(cast(Speaker, entry["speaker"]), entry["text"])
        for entry in fit_transcript(lines)
    ]


def _started_at(session: Session, conversation_id: int) -> datetime:
    conversation = get_conversation(session, conversation_id)
    assert conversation is not None  # just checked as owned
    return conversation.created_at


def build_service(settings: AgentSettings) -> AgentService:
    """The real service. Raises ConfigError first if a model name or the key is missing,
    then if the price table is not valid, then if a daily cost limit is set but a model has
    no price."""
    model = make_openai_model_client(
        settings.openai_api_key,
        settings.agent_model,
        base_url=settings.openai_base_url,
        reasoning_effort=settings.reasoning_effort,
    )
    embedding_client = make_openai_embedding_client(
        settings.openai_api_key,
        settings.embedding_model,
        base_url=settings.openai_base_url,
        dimensions=EMBEDDING_DIMENSIONS,
    )
    sessions = make_sessionmaker(make_engine(settings.database_url))
    # Read even without a spending limit: the staff usage summary prices the day's calls.
    prices = load_prices()
    return AgentService(
        sessions=sessions,
        model=model,
        store=make_store_client(settings.backend_url, settings.store_service_token),
        memories=Memories(
            sessions=sessions,
            model=model,
            embedder=Embedder(embedding_client),
            record_call=_call_recorder(sessions),
        ),
        enable_eval_modes=settings.enable_eval_modes,
        spending=_spending_guard(settings, prices),
        prices=prices,
        context_tokens=settings.model_context_tokens,
    )


def _spending_guard(settings: AgentSettings, prices: Mapping[str, Price]) -> SpendingGuard | None:
    if settings.daily_cost_limit_usd is None:
        return None
    # Checked at start-up rather than discovered at the first call: once the unpriced
    # model had been used, the guard would pause the demo for the rest of the day.
    if settings.agent_model not in prices or settings.embedding_model not in prices:
        raise ConfigError(
            "DAILY_COST_LIMIT_USD needs a price for AGENT_MODEL and EMBEDDING_MODEL in "
            "agent/prices.json."
        )
    return SpendingGuard(limit_usd=settings.daily_cost_limit_usd, prices=prices)


def _call_recorder(sessions: sessionmaker[Session]) -> CallRecorder:
    """Saves memory and embedding calls in model_calls, under the conversation they served."""

    def record(
        conversation_id: int, record: ModelCallRecord, purpose: Literal["memory", "embedding"]
    ) -> None:
        DbTurnRecorder(sessions, conversation_id).add_model_call(record, purpose)

    return record
