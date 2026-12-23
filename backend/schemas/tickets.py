import json
import math
import re
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, StringConstraints

from backend.schemas.common import BodyId, InputModel, NoNul, OutputModel

TicketStatus = Literal["open", "closed"]

TicketReason = Annotated[str, Field(min_length=1, max_length=200), NoNul]
LongText = Annotated[str, Field(min_length=1, max_length=5000), NoNul]

# Transcript limits. Depth counts the transcript list itself as level 1. Size is the
# compact JSON encoding in UTF-8 bytes, the closest stand-in for what Postgres stores.
MAX_TRANSCRIPT_ENTRIES = 500
MAX_TRANSCRIPT_DEPTH = 20
MAX_TRANSCRIPT_BYTES = 256 * 1024
# Postgres jsonb stores numbers as numeric and writes them back without exponents, so
# `1e308` (6 bytes sent) comes back as 309 digits and slips past the size cap. Within
# these bounds every number stays short and survives the round trip unchanged.
MAX_TRANSCRIPT_NUMBER = 10**15
MIN_TRANSCRIPT_FRACTION = 1e-6
NUMBER_RANGE_PROBLEM = (
    "must only contain numbers from -10^15 to 10^15, and a non-zero decimal must be at "
    "least 10^-6 in size"
)

# The transcript is stored exactly as sent. The input models strip whitespace from strings,
# and without this override that would reach the transcript's keys too.
VerbatimKey = Annotated[str, StringConstraints(strip_whitespace=False)]
Transcript = list[dict[VerbatimKey, Any]]

# A JSON `\ud800`-style escape decodes to half of a UTF-16 pair, which UTF-8 (and so
# Postgres) cannot hold. It is found explicitly so the caller gets one fixed message
# rather than the encoder's error, which names the codec, the character and its position.
_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
INVALID_TEXT_PROBLEM = (
    "must contain only valid Unicode text; an unpaired \\u escape in a key or value is not allowed"
)


def _transcript_problem(value: Any, depth: int) -> str | None:
    """Return why a transcript part cannot be stored, or None.

    The messages never quote keys or values: transcript text is customer data and must
    not come back as part of an error the agent reads.
    """
    if isinstance(value, str):
        return _text_problem(value)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _number_problem(value)
    if not isinstance(value, dict | list):
        return None
    # Checked before descending, so a hostile 10,000-level transcript stops at level 21.
    if depth > MAX_TRANSCRIPT_DEPTH:
        return f"must not be nested more than {MAX_TRANSCRIPT_DEPTH} levels deep"
    children: list[Any] = [*value.keys(), *value.values()] if isinstance(value, dict) else value
    for child in children:
        problem = _transcript_problem(child, depth + 1)
        if problem:
            return problem
    return None


def _text_problem(value: str) -> str | None:
    if "\x00" in value:
        return "must not contain the NUL character (\\u0000)"
    if _LONE_SURROGATE.search(value):
        return INVALID_TEXT_PROBLEM
    return None


def _number_problem(value: int | float) -> str | None:
    """The messages never quote the number, for the same reason as transcript text."""
    if isinstance(value, float) and not math.isfinite(value):
        return "must not contain NaN or Infinity"
    size = abs(value)
    if size > MAX_TRANSCRIPT_NUMBER:
        return NUMBER_RANGE_PROBLEM
    if isinstance(value, float) and 0 < size < MIN_TRANSCRIPT_FRACTION:
        return NUMBER_RANGE_PROBLEM
    return None


def check_transcript(transcript: Transcript) -> Transcript:
    """Reject transcripts Postgres cannot store as JSONB, or that are unreasonably large."""
    problem = _transcript_problem(transcript, depth=1)
    if problem:
        raise ValueError(f"the transcript {problem}")
    size = len(json.dumps(transcript, separators=(",", ":"), ensure_ascii=False).encode())
    if size > MAX_TRANSCRIPT_BYTES:
        raise ValueError(f"the transcript must be at most {MAX_TRANSCRIPT_BYTES} bytes as JSON")
    return transcript


TranscriptIn = Annotated[
    Transcript, Field(max_length=MAX_TRANSCRIPT_ENTRIES), AfterValidator(check_transcript)
]


def check_text(value: str) -> str:
    """Reject text Postgres cannot store: NUL, or half of a UTF-16 surrogate pair."""
    problem = _text_problem(value)
    if problem:
        raise ValueError(problem)
    return value


# Like NoNul, but also catches lone surrogates, which would otherwise fail in the database
# driver as a 500 whose message names the codec.
StorableText = AfterValidator(check_text)

NoteBody = Annotated[str, Field(min_length=1, max_length=5000), StorableText]
HandoffLabel = Annotated[str, Field(min_length=1, max_length=200), StorableText]
HandoffText = Annotated[str, Field(min_length=1, max_length=300), StorableText]
MAX_HANDOFF_ITEMS = 10

HandoffTrigger = Literal[
    "model_requested",
    "tool_failures",
    "round_limit",
    "model_failure",
    "policy_requires_escalation",
    "customer_requested_human",
]
PolicyDecision = Literal["Allowed", "Denied", "MustEscalate"]


class CheckedFactIn(InputModel):
    """Something the agent looked up, and what it found."""

    what: HandoffLabel
    found: HandoffText


class AttemptIn(InputModel):
    """Something the agent tried, its result and the policy decision, if one was made."""

    action: HandoffLabel
    result: HandoffText
    decision: PolicyDecision | None
    decision_reason: HandoffText | None


class HandoffSummaryIn(InputModel):
    """The structured summary a person reads instead of the whole conversation.

    Every field is required (null where the schema allows it), matching the strict
    schema the agent's summary call produces, so a partial summary is a 422.
    """

    source: Literal["model", "fallback"] = Field(
        description="model: written by the summary call; fallback: written by code."
    )
    trigger: HandoffTrigger
    customer_goal: HandoffText
    order_id: BodyId | None
    checked: Annotated[list[CheckedFactIn], Field(max_length=MAX_HANDOFF_ITEMS)]
    tried: Annotated[list[AttemptIn], Field(max_length=MAX_HANDOFF_ITEMS)]
    stop_reason: HandoffText
    next_step: HandoffText


class TicketCreate(InputModel):
    customer_id: BodyId
    order_id: BodyId | None = None
    reason: TicketReason
    summary: LongText
    transcript: TranscriptIn = Field(default_factory=list)
    # Optional so callers from before the structured summary existed still work.
    handoff: HandoffSummaryIn | None = None


class ReplyCreate(InputModel):
    body: LongText


class NoteCreate(InputModel):
    body: NoteBody


class TicketNoteOut(OutputModel):
    id: int
    body: str
    created_at: datetime


class TicketReplyOut(OutputModel):
    id: int
    body: str
    created_at: datetime


class TicketSummary(OutputModel):
    id: int
    customer_id: int
    order_id: int | None
    status: TicketStatus
    reason: str
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None


class TicketOut(TicketSummary):
    summary: str
    transcript: Transcript
    replies: list[TicketReplyOut]
    handoff: dict[str, Any] | None
    notes: list[TicketNoteOut]
