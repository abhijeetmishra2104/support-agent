"""Request and response bodies of the agent API."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import Path
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictInt,
    StringConstraints,
    model_validator,
)

from agent.loop import Outcome
from agent.memory import MemoryType
from agent.tools.base import EscalationTrigger
from agent.tools.store_client import MAX_DB_INT

MAX_MESSAGE_LENGTH = 4000

# Ids above the Postgres INTEGER range would fail in the database as a 500, so they are
# refused as 422 before any query.
PathId = Annotated[int, Path(ge=1, le=MAX_DB_INT)]
# Strict: "1" and true are refused rather than coerced into an id.
BodyId = Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
MemoryMode = Literal["memories", "full_history", "off"]
# Enough for every earlier session of an eval case, and a cap on one turn's replay size.
MAX_HISTORY_CONVERSATIONS = 10


def _reject_nul(value: str) -> str:
    # The fixed message matters: validation errors are returned, and must not quote input.
    if "\x00" in value:
        raise ValueError("must not contain the NUL character (\\u0000)")
    return value


def _check_password(value: SecretStr) -> SecretStr:
    """The store's rules for a password, so it never answers 422 (a 503 here) for one: no
    NUL, and no lone UTF-16 surrogate, which has no UTF-8 form to send. Plain str fields
    refuse those already while the JSON is parsed; a SecretStr does not."""
    text = value.get_secret_value()
    _reject_nul(text)
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ValueError("must be valid Unicode text") from None
    return value


def _reject_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class InputModel(BaseModel):
    # Unknown fields are refused, so a body like {"content": ..., "role": "system"} cannot
    # look as if it did something.
    model_config = ConfigDict(extra="forbid")


class HealthOut(BaseModel):
    status: Literal["ok"]


class ConversationCreate(InputModel):
    # No customer_id: the customer comes from the session cookie, and a body naming one is
    # refused (extra fields are forbidden) rather than quietly ignored.
    # "full_history" replays the named earlier conversations instead of the saved notes,
    # so the evals can compare the two; "off" uses neither, for the evals' ablation.
    memory_mode: MemoryMode = "memories"
    history_conversation_ids: Annotated[
        list[BodyId], Field(max_length=MAX_HISTORY_CONVERSATIONS)
    ] = Field(default_factory=list)

    @model_validator(mode="after")
    def _history_only_in_full_history_mode(self) -> "ConversationCreate":
        if self.history_conversation_ids and self.memory_mode != "full_history":
            raise ValueError("history_conversation_ids is only allowed with full_history")
        return self


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_id: int
    created_at: datetime
    memory_mode: MemoryMode
    ended_at: datetime | None


class MessageIn(InputModel):
    content: Annotated[
        str, Field(min_length=1, max_length=MAX_MESSAGE_LENGTH), AfterValidator(_reject_nul)
    ]


class ToolCallOut(BaseModel):
    call_id: str
    name: str
    arguments: str
    ok: bool
    error: str | None


class NoteOut(BaseModel):
    """A saved note as a turn reports it."""

    id: int
    type: MemoryType
    text: str
    created_at: datetime


class TurnMemoryOut(NoteOut):
    # "context": in the block sent with the turn; "search": found by search_memory.
    source: Literal["context", "search"]


class MemoriesEventOut(BaseModel):
    """The data of a streamed `memories` event."""

    source: Literal["context", "search"]
    memories: list[NoteOut]


class TurnOut(BaseModel):
    reply: str
    outcome: Outcome
    tool_calls: list[ToolCallOut]
    memories: list[TurnMemoryOut] = Field(default_factory=list)


class MemoryOut(BaseModel):
    """One active memory. Status and replacement links stay internal."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    type: MemoryType
    text: str
    source_conversation_id: int | None
    created_at: datetime


class EndOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    conversation_id: int
    ended_at: datetime
    # "migrated": the conversation was already over when memory was added.
    reason: Literal["requested", "idle", "migrated"]
    # True when an earlier end did the work; nothing is extracted again.
    already_ended: bool
    # "skipped": already ended, or a full-history conversation.
    extraction: Literal["ok", "failed", "skipped"]
    memories: list[MemoryOut]  # saved by this end, added or replacing an older one


class MemoryListOut(BaseModel):
    customer_id: int
    memories: list[MemoryOut]  # active only, newest first


class MemoriesDeletedOut(BaseModel):
    customer_id: int
    deleted: int  # rows removed, superseded ones included


# "human" is a reply a person posted on the conversation's ticket in the store. "handoff"
# records an escalation: the ticket it opened or noted, and what started it.
TranscriptKind = Literal["user", "assistant", "tool_call", "tool_result", "human", "handoff"]
ConversationStatus = Literal["open", "escalated"]


class TranscriptEntry(BaseModel):
    """One visible step of a conversation. Fields that do not apply to a kind are null.

    For a human reply, `id` is the store's reply id, so it can repeat an agent message's id.
    """

    id: int
    kind: TranscriptKind
    created_at: datetime
    text: str | None = None  # user, assistant and human
    tool_name: str | None = None  # tool_call and tool_result
    call_id: str | None = None  # tool_call and tool_result
    arguments: str | None = None  # tool_call
    output: str | None = None  # tool_result: the JSON string the model received
    ticket_id: int | None = None  # human: the reply's ticket; handoff: the escalation's
    trigger: EscalationTrigger | None = None  # handoff
    action: Literal["created", "noted"] | None = None  # handoff


class TranscriptOut(BaseModel):
    id: int
    customer_id: int
    created_at: datetime
    # "escalated" while a ticket is open; ticket_id is that ticket, else null.
    status: ConversationStatus
    ticket_id: int | None
    # False when the store could not be read, so human replies may be missing.
    human_replies_complete: bool
    messages: list[TranscriptEntry]  # agent steps and human replies, oldest first


class ModelUsageOut(BaseModel):
    """One model's share of a conversation, for one purpose. Counts only: no message content."""

    model: str
    # "turn": the agent loop; "handoff": the summary written when the conversation escalates;
    # "memory": extraction and add/update/skip decisions; "embedding": embedding calls.
    purpose: Literal["turn", "handoff", "memory", "embedding"] = "turn"
    calls: int  # every attempt, failed ones included
    failed_calls: int
    # Sums, with tokens the API did not report counted as 0. Input includes the cached part,
    # as the API reports it.
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    latency_ms: int  # summed over attempts


class UsageOut(BaseModel):
    conversation_id: int
    models: list[ModelUsageOut]  # sorted by model name, then purpose


class UsageWindowOut(BaseModel):
    """One window of the staff usage summary: counts and cost only, never content or ids."""

    since: datetime  # a UTC midnight; the window runs until now
    conversations_started: int
    messages: int  # the customers' messages only
    model_calls: int  # every attempt, failed ones included
    model_errors: int
    # Priced as the spending guard prices it; null when a model with tokens has no price.
    cost_usd: float | None
    # Counted in memory since `refusal_counts_since`.
    refused_rate_limit: int
    refused_spending_limit: int
    tickets_opened: int


class DailyLimitOut(BaseModel):
    limit_usd: float
    used_usd: float | None  # today's cost; null when it cannot be priced
    used_fraction: float | None  # null when the cost is unknown or the limit is $0
    # Whether messages are refused now: the cost is over the limit, or unknown.
    paused: bool


class UsageSummaryOut(BaseModel):
    generated_at: datetime
    today: UsageWindowOut
    last_7_days: UsageWindowOut  # today and the six days before
    daily_limit: DailyLimitOut | None  # null when no daily cost limit is set
    refusal_counts_since: datetime  # when this process started counting
    refusal_counts_note: str


# The store's own limits, so a request the store would refuse never reaches it. Email is
# RFC 5321's maximum; passwords are capped so hashing one stays cheap.
MAX_EMAIL_LENGTH = 320
MAX_PASSWORD_LENGTH = 128


class LoginIn(InputModel):
    # Trimmed as the store trims it, so a blank email is refused here rather than by the
    # store (which the agent would report as the store failing).
    email: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_EMAIL_LENGTH),
        AfterValidator(_reject_nul),
    ]
    # SecretStr keeps the password out of every repr, log line and traceback; the schema
    # marks it write-only.
    password: Annotated[
        SecretStr,
        Field(min_length=1, max_length=MAX_PASSWORD_LENGTH),
        AfterValidator(_check_password),
    ]


class AccountOut(BaseModel):
    """Who is signed in. Never an email, a password or a hash."""

    id: int
    name: str
    role: Literal["customer", "staff"]


class MeOut(BaseModel):
    """Who is signed in on this browser, as a customer and as staff; null for neither."""

    customer: AccountOut | None
    staff: AccountOut | None


# The store's limit on a reply's length.
MAX_REPLY_LENGTH = 5000


class ConsoleReplyIn(InputModel):
    body: Annotated[
        str,
        Field(min_length=1, max_length=MAX_REPLY_LENGTH),
        AfterValidator(_reject_nul),
        AfterValidator(_reject_blank),
    ]


class ErrorBody(BaseModel):
    """The body of every non-2xx response."""

    code: str
    message: str
