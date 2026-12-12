"""The agent service: what the API and the terminal chat both call.

It ties the pieces together for one request: the conversation's history from the database,
the session customer for the tools, today's instructions, a recorder that saves the turn,
and the conversation's handoff to a person. Everything it needs is passed in, so tests swap
the model, store, sleep and clock.

Whether a person closed the conversation's ticket is asked of the store at the start of
each turn and on each transcript read, and only while a ticket is open.
"""

import heapq
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from sqlalchemy.orm import Session, sessionmaker

from agent.config import AgentSettings
from agent.conversations import (
    ConversationNotFound,
    DbTurnRecorder,
    create_conversation,
    get_conversation,
    list_transcript,
    load_history,
    load_recent_history,
    usage_by_model,
)
from agent.db import make_engine, make_sessionmaker
from agent.handoff import ConversationHandoff
from agent.llm import ModelClient, make_openai_model_client
from agent.loop import TurnEvent, run_turn
from agent.models import Conversation
from agent.prompts import build_instructions
from agent.schemas import TranscriptOut, UsageOut
from agent.tools.base import ToolContext, utc_now
from agent.tools.store_client import StoreClient, StoreNotFound, make_store_client


class CustomerNotFound(Exception):  # noqa: N818 (the plan fixes the name)
    pass


def _utc_today() -> date:
    return datetime.now(UTC).date()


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

    def start_conversation(self, customer_id: int) -> Conversation:
        """Start a conversation for a customer the store knows.

        Raises CustomerNotFound, or StoreUnavailable when the store cannot say.
        """
        try:
            self.store.get_customer(customer_id)
        except StoreNotFound:
            raise CustomerNotFound() from None
        with self.sessions.begin() as session:
            return create_conversation(session, customer_id)

    def send_message(self, conversation_id: int, text: str) -> Iterator[TurnEvent]:
        """Check the conversation now, then return the turn's events to be run lazily.

        Not a generator itself, so a missing conversation raises here, before a streamed
        response has started and can no longer become a 404.
        """
        with self.sessions() as session:
            conversation = get_conversation(session, conversation_id)
            if conversation is None:
                raise ConversationNotFound()
        handoff = self._handoff(conversation)
        handoff.sync()
        with self.sessions() as session:
            history = load_history(session, conversation_id)
            # Read after sync, which may just have closed the ticket.
            recent_history = load_recent_history(session, conversation_id)
        return run_turn(
            model=self.model,
            # The customer comes from the stored conversation, never from the request.
            tool_context=ToolContext(
                customer_id=conversation.customer_id,
                store=self.store,
                now=self.now,
                escalator=handoff,
            ),
            # A code-written line from the database's state. Human replies are not passed
            # to the model.
            instructions=build_instructions(self.today(), escalated=handoff.is_escalated()),
            history=history,
            recent_history=recent_history,
            user_text=text,
            recorder=DbTurnRecorder(self.sessions, conversation_id),
            sleep=self.sleep,
            clock=self.clock,
        )

    def transcript(self, conversation_id: int) -> TranscriptOut:
        """The conversation with human replies merged in by time, agent steps first on a tie.

        If the store cannot be read, the agent's own steps are still returned, marked as
        possibly missing human replies.
        """
        with self.sessions() as session:
            conversation = get_conversation(session, conversation_id)
            if conversation is None:
                raise ConversationNotFound()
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

    def usage(self, conversation_id: int) -> UsageOut:
        """Tokens, attempts and latency per model, for cost reports. No message content."""
        with self.sessions() as session:
            if get_conversation(session, conversation_id) is None:
                raise ConversationNotFound()
            return UsageOut(
                conversation_id=conversation_id,
                models=usage_by_model(session, conversation_id),
            )

    def _handoff(self, conversation: Conversation) -> ConversationHandoff:
        return ConversationHandoff(
            sessions=self.sessions,
            conversation_id=conversation.id,
            customer_id=conversation.customer_id,
            store=self.store,
            model=self.model,
            sleep=self.sleep,
            clock=self.clock,
        )


def build_service(settings: AgentSettings) -> AgentService:
    """The real service. Raises ConfigError first if the model name or key is missing."""
    model = make_openai_model_client(
        settings.openai_api_key,
        settings.agent_model,
        base_url=settings.openai_base_url,
        reasoning_effort=settings.reasoning_effort,
    )
    return AgentService(
        sessions=make_sessionmaker(make_engine(settings.database_url)),
        model=model,
        store=make_store_client(settings.backend_url),
    )
