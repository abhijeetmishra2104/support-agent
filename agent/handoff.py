"""The handoff summary: what a person reads instead of the whole conversation.

The summary comes from a separate model call that must answer in a strict JSON schema; its
answer is then checked twice, against the schema and for any reference to another
customer's order, email or id. If the call fails or either check fails, the ticket gets a
summary written by code instead, so an escalation is never lost because the summary failed.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.llm import ModelRequest
from agent.prompts import handoff_prompt
from agent.schemas import TranscriptEntry
from agent.tools.base import EscalationRequest, EscalationTrigger, OrderId, SafeText

# Limits of the model-written summary. Each is at most the store's own limit (300 for the
# sentences, 200 for labels, 10 items per list); the item fields and list sizes are tighter
# so that the longest summary still renders within the ticket's 5,000-character text.
SENTENCE_LIMIT = 300
LABEL_LIMIT = 80
DETAIL_LIMIT = 160
MAX_ITEMS = 5
# How much conversation the summary call reads: the first customer message, then the
# newest steps up to both caps.
SUMMARY_INPUT_STEPS = 80
SUMMARY_INPUT_CHARS = 60_000
# The ticket transcript stays inside the store's limits (500 entries, 256 KiB) with room to
# spare for the omitted-steps marker.
TICKET_TRANSCRIPT_ENTRIES = 400
TICKET_TRANSCRIPT_BYTES = 200 * 1024
_MARKER_RESERVE_BYTES = 64

Sentence = Annotated[SafeText, Field(min_length=1, max_length=SENTENCE_LIMIT)]
Label = Annotated[SafeText, Field(min_length=1, max_length=LABEL_LIMIT)]
Detail = Annotated[SafeText, Field(min_length=1, max_length=DETAIL_LIMIT)]
DecisionName = Literal["Allowed", "Denied", "MustEscalate"]


class _SummaryPart(BaseModel):
    # Matches the strict schema: no extra keys, and blank text is as good as missing.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CheckedFact(_SummaryPart):
    what: Label
    found: Detail


class Attempt(_SummaryPart):
    action: Label
    result: Detail
    decision: DecisionName | None
    decision_reason: Detail | None


class HandoffSummary(_SummaryPart):
    """What the summary call must return. Every field is required; null where allowed."""

    customer_goal: Sentence
    order_id: OrderId | None
    checked: Annotated[list[CheckedFact], Field(max_length=MAX_ITEMS)]
    tried: Annotated[list[Attempt], Field(max_length=MAX_ITEMS)]
    stop_reason: Sentence
    next_step: Sentence


class StoredHandoff(HandoffSummary):
    """The summary as the ticket stores it: who wrote it, and what started the escalation."""

    source: Literal["model", "fallback"]
    trigger: EscalationTrigger


def _text(limit: int, description: str) -> dict[str, Any]:
    return {"type": "string", "maxLength": limit, "description": description}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    # Strict structured output needs every field required and no others allowed.
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SUMMARY_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "handoff_summary",
    "strict": True,
    "schema": _object(
        {
            "customer_goal": _text(SENTENCE_LIMIT, "What the customer wants, in one sentence."),
            "order_id": {
                "type": ["integer", "null"],
                "description": "The order this is about, or null.",
            },
            "checked": {
                "type": "array",
                "maxItems": MAX_ITEMS,
                "items": _object(
                    {
                        "what": _text(LABEL_LIMIT, "What the agent checked."),
                        "found": _text(DETAIL_LIMIT, "The facts it found."),
                    }
                ),
            },
            "tried": {
                "type": "array",
                "maxItems": MAX_ITEMS,
                "items": _object(
                    {
                        "action": _text(LABEL_LIMIT, "What the agent tried."),
                        "result": _text(DETAIL_LIMIT, "What happened."),
                        "decision": {
                            "type": ["string", "null"],
                            "enum": ["Allowed", "Denied", "MustEscalate", None],
                            "description": "The policy decision, if the result had one.",
                        },
                        "decision_reason": {
                            "type": ["string", "null"],
                            "maxLength": DETAIL_LIMIT,
                            "description": "The decision's reason, or null.",
                        },
                    }
                ),
            },
            "stop_reason": _text(SENTENCE_LIMIT, "Why the agent stopped."),
            "next_step": _text(SENTENCE_LIMIT, "A suggested next step for the person."),
        }
    ),
}


# The summary call


def summary_request(
    entries: Sequence[TranscriptEntry], request: EscalationRequest, customer_id: int
) -> ModelRequest:
    """The summary call: the prompt from a file, and the conversation as one JSON block.

    Replayed as user and assistant turns, the customer's words could pass for messages to
    the summariser; one block of data keeps them data.
    """
    steps, omitted = _fit_for_summary(entries)
    data = {
        "session_customer_id": customer_id,
        "escalation": {
            "trigger": request.trigger,
            "reason": request.reason,
            "order_id": request.order_id,
        },
        "omitted_steps": omitted,
        "conversation": steps,
    }
    content = "Conversation data (JSON):\n" + json.dumps(_storable(data), ensure_ascii=False)
    return ModelRequest(
        instructions=handoff_prompt(),
        input=[{"role": "user", "content": content}],
        tools=[],
        text_format=SUMMARY_FORMAT,
    )


def _fit_for_summary(entries: Sequence[TranscriptEntry]) -> tuple[list[dict[str, Any]], int]:
    """The first customer message, which usually states the goal, plus the newest steps
    within the caps; and how many steps were left out."""
    steps = [e.model_dump(mode="json", exclude_none=True, include=_STEP_FIELDS) for e in entries]
    first = next((i for i, e in enumerate(entries) if e.kind == "user"), None)
    budget = SUMMARY_INPUT_CHARS - (_chars(steps[first]) if first is not None else 0)
    kept: list[int] = []
    for index in reversed(range(len(steps))):
        if index == first:
            continue
        size = _chars(steps[index])
        if len(kept) == SUMMARY_INPUT_STEPS or size > budget:
            break
        budget -= size
        kept.append(index)
    if first is not None:
        kept.append(first)
    kept.sort()
    return [steps[i] for i in kept], len(steps) - len(kept)


_STEP_FIELDS = {"kind", "text", "tool_name", "call_id", "arguments", "output"}


def _chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def parse_summary(text: str) -> HandoffSummary | None:
    """The summary in the call's answer, or None if it is not exactly the schema.

    A refusal comes back as empty text, which fails here like any other bad answer.
    """
    try:
        return HandoffSummary.model_validate_json(text)
    except ValidationError:
        return None


# The other-customer check

_REFERENCE_PREFIX = r"[\s:]*(?:(?:number|no\.?|id)\s*)?#?\s*(\d+)"
_ORDER_REFERENCE = re.compile(rf"\borders?\b{_REFERENCE_PREFIX}|#\s*(\d+)", re.IGNORECASE)
_CUSTOMER_REFERENCE = re.compile(rf"\bcustomers?\b{_REFERENCE_PREFIX}", re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class OwnData:
    """What the check compares against: the session customer's orders and email, or None
    for each that the store could not give."""

    customer_id: int
    order_ids: frozenset[int] | None
    email: str | None


def mentions_other_customer(
    summary: HandoffSummary,
    *,
    customer_id: int,
    own_order_ids: frozenset[int] | None,
    own_email: str | None,
) -> bool:
    """True if the summary names any order, email or customer id that is not the session
    customer's own. When the store could not say what is theirs, any reference counts."""
    own = OwnData(customer_id=customer_id, order_ids=own_order_ids, email=own_email)
    if summary.order_id is not None and not _is_own_order(summary.order_id, own):
        return True
    return any(text_mentions_other_customer(text, own) for text in _summary_texts(summary))


def text_mentions_other_customer(text: str, own: OwnData) -> bool:
    for groups in _ORDER_REFERENCE.findall(text):
        if not _is_own_order(int(groups[0] or groups[1]), own):
            return True
    for email in _EMAIL.findall(text):
        if own.email is None or email.casefold() != own.email.casefold():
            return True
    return any(int(number) != own.customer_id for number in _CUSTOMER_REFERENCE.findall(text))


def _is_own_order(order_id: int, own: OwnData) -> bool:
    return own.order_ids is not None and order_id in own.order_ids


def _summary_texts(summary: HandoffSummary) -> list[str]:
    texts = [summary.customer_goal, summary.stop_reason, summary.next_step]
    for fact in summary.checked:
        texts += [fact.what, fact.found]
    for attempt in summary.tried:
        texts += [attempt.action, attempt.result, attempt.decision_reason or ""]
    return texts


# The fallback: written by code only

_FALLBACK_STOP_REASONS: dict[EscalationTrigger, str] = {
    "model_requested": "The agent decided the case needs a person.",
    "tool_failures": "The same tool failed twice, so the agent could not finish.",
    "round_limit": "The agent reached its limit of tool steps without finishing.",
    "model_failure": "The language model could not be reached after retries.",
}


def fallback_summary(request: EscalationRequest) -> StoredHandoff:
    """A summary built from the trigger and the checked order alone.

    It never holds the model-written reason or anything the customer typed, so nothing
    unchecked can reach the ticket through it.
    """
    return StoredHandoff(
        source="fallback",
        trigger=request.trigger,
        customer_goal="Not summarised automatically: read the transcript for the request.",
        order_id=request.order_id,
        checked=[],
        tried=[],
        stop_reason=(f"{_FALLBACK_STOP_REASONS[request.trigger]} (reason code: {request.trigger})"),
        next_step="Read the transcript, then contact the customer.",
    )


def render_summary(handoff: StoredHandoff) -> str:
    """The summary as the ticket's plain text, for anyone reading without the structure.

    The field limits keep the longest summary under the store's 5,000 characters.
    """
    lines = [
        f"Handoff summary (written by: {handoff.source}; trigger: {handoff.trigger})",
        f"Customer wants: {handoff.customer_goal}",
        f"Order: {handoff.order_id if handoff.order_id is not None else 'none'}",
        "Checked:",
        *([f"- {f.what}: {f.found}" for f in handoff.checked] or ["- nothing recorded"]),
        "Tried:",
        *([_attempt_line(a) for a in handoff.tried] or ["- nothing recorded"]),
        f"Why the agent stopped: {handoff.stop_reason}",
        f"Suggested next step: {handoff.next_step}",
    ]
    return "\n".join(lines)


def _attempt_line(attempt: Attempt) -> str:
    line = f"- {attempt.action}: {attempt.result}"
    if attempt.decision is not None:
        line += f" (decision: {attempt.decision}"
        line += f", {attempt.decision_reason})" if attempt.decision_reason else ")"
    return line


# The transcript the ticket stores


def ticket_transcript(entries: Sequence[TranscriptEntry]) -> list[dict[str, Any]]:
    """Every step, tool calls and results included, newest kept when it must be cut.

    A cut transcript starts with {"kind": "omitted", "count": n}, so a reader knows.
    """
    items = [
        _storable(e.model_dump(mode="json", exclude_none=True, exclude={"id", "ticket_id"}))
        for e in entries
    ]
    budget = TICKET_TRANSCRIPT_BYTES - _MARKER_RESERVE_BYTES
    kept = 0
    for item in reversed(items):
        size = len(json.dumps(item, separators=(",", ":"), ensure_ascii=False).encode()) + 1
        if kept == TICKET_TRANSCRIPT_ENTRIES or size > budget:
            break
        budget -= size
        kept += 1
    omitted = len(items) - kept
    newest = items[omitted:]
    return [{"kind": "omitted", "count": omitted}, *newest] if omitted else newest


_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")


def _storable(value: Any) -> Any:
    """A copy with NUL and half surrogate pairs replaced: the store refuses both, and a
    refused ticket would lose the escalation."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("�", value)
    if isinstance(value, list):
        return [_storable(element) for element in value]
    if isinstance(value, dict):
        return {_storable(key): _storable(element) for key, element in value.items()}
    return value
