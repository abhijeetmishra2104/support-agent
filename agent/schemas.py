"""Request and response bodies of the agent API."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import Path
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt

from agent.loop import Outcome
from agent.tools.base import EscalationTrigger
from agent.tools.store_client import MAX_DB_INT

MAX_MESSAGE_LENGTH = 4000

# Ids above the Postgres INTEGER range would fail in the database as a 500, so they are
# refused as 422 before any query.
PathId = Annotated[int, Path(ge=1, le=MAX_DB_INT)]


def _reject_nul(value: str) -> str:
    # The fixed message matters: validation errors are returned, and must not quote input.
    if "\x00" in value:
        raise ValueError("must not contain the NUL character (\\u0000)")
    return value


class InputModel(BaseModel):
    # Unknown fields are refused, so a body like {"content": ..., "role": "system"} cannot
    # look as if it did something.
    model_config = ConfigDict(extra="forbid")


class HealthOut(BaseModel):
    status: Literal["ok"]


class ConversationCreate(InputModel):
    # Strict: "1" and true are refused rather than coerced into a customer id.
    customer_id: Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_id: int
    created_at: datetime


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


class TurnOut(BaseModel):
    reply: str
    outcome: Outcome
    tool_calls: list[ToolCallOut]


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
    # "turn": the agent loop; "handoff": the summary written when the conversation escalates.
    purpose: Literal["turn", "handoff"] = "turn"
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


class ErrorBody(BaseModel):
    """The body of every non-2xx response."""

    code: str
    message: str
