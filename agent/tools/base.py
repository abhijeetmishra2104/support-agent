"""The pieces every tool shares: its context, its result and its definition.

A tool result is what the model reads next, so failures are short sentences with a code,
never exception text or a stack trace, and they never quote the arguments the model sent.
"""

import json
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Protocol, get_args

from pydantic import AfterValidator, Field, StrictInt

from agent.policy.decisions import Denied, MustEscalate
from agent.policy.facts import OrderFacts
from agent.tools.schemas import OrderSummaryView
from agent.tools.store_client import MAX_DB_INT, StoreClient


def utc_now() -> datetime:
    return datetime.now(UTC)


# What started an escalation: the model asking for it, or one of the automatic triggers.
# The last two are opened by the loop when a policy decision must escalate and when the
# customer clearly asks for a person.
EscalationTrigger = Literal[
    "model_requested",
    "tool_failures",
    "round_limit",
    "model_failure",
    "policy_requires_escalation",
    "customer_requested_human",
]
# Why the model asked for a person: a fixed list, so no model-written text reaches a ticket.
ReasonCode = Literal[
    "customer_requested_human",
    "fraud",
    "safety",
    "legal_threat",
    "policy_requires_escalation",
    "unresolved",
    "other",
]
REASON_CODES: tuple[str, ...] = get_args(ReasonCode)


@dataclass(frozen=True, kw_only=True)
class EscalationRequest:
    trigger: EscalationTrigger
    # A ReasonCode for model_requested; the trigger itself for the automatic triggers.
    reason: str
    # Already checked as the session customer's order, or None.
    order_id: int | None


@dataclass(frozen=True, kw_only=True)
class EscalationResult:
    ticket_id: int
    action: Literal["created", "noted"]


class Escalator(Protocol):
    """The conversation's handoff to a person: agent/handoff.py, or a fake in tests."""

    def is_escalated(self) -> bool:
        """Whether a ticket is open for the conversation, read fresh on every call."""
        ...

    def escalate(
        self, request: EscalationRequest, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        """Open a ticket, or note the open one. Raises the store client's exceptions."""
        ...

    def write_guard(self) -> AbstractContextManager[bool]:
        """What a write tool runs inside, from its escalated check to the end of its store
        write: hold the lock escalations take until the context exits, and give whether the
        conversation is escalated, read under that lock. Required, so no write can run
        unlocked by accident; a test fake with no lock to take only checks."""
        ...


@dataclass(frozen=True)
class MemoryNote:
    """A saved note about the session customer, as the memory tools and the loop see it.

    Defined here rather than taken from agent/memory, so the tools and the loop never
    import the memory package; the service converts between the two.
    """

    id: int
    type: str
    text: str
    created_at: datetime

    def saved_on(self) -> str:
        """The UTC day the note was saved: the time of day tells the model nothing."""
        return self.created_at.astimezone(UTC).date().isoformat()


class MemoryUnavailableError(Exception):
    """The saved notes could not be read or changed (the database or embeddings are down)."""


class MemoryAccess(Protocol):
    """One customer's saved notes, bound by the service to the conversation's customer, so
    no call can name another customer."""

    def search(self, query: str) -> list[MemoryNote]:
        """The active notes most relevant to `query`. Raises MemoryUnavailableError."""
        ...

    def forget(self, memory_id: int | None) -> int:
        """Delete one note, or all of them for None; return how many were deleted. Raises
        MemoryUnavailableError."""
        ...


class _NoMemory:
    """The memory of a context built without one (memory off, or a full-history
    conversation). Both calls fail as unavailable: answering "nothing saved" or "0 deleted"
    would tell the customer something untrue about notes that may well exist."""

    def search(self, query: str) -> list[MemoryNote]:
        raise MemoryUnavailableError()

    def forget(self, memory_id: int | None) -> int:
        raise MemoryUnavailableError()


# The default, so every context built before memory existed (policy tests included) is
# unchanged and still valid.
NO_MEMORY: MemoryAccess = _NoMemory()


def no_earlier_texts() -> Sequence[str]:
    return ()


@dataclass(frozen=True)
class ToolContext:
    """What a handler may trust. The customer comes from the conversation, never the model.

    `now` is the clock the policy reads, passed in so tests and evals can fix the date.
    `escalator` has no default, so no context can be built that skips the escalated-state
    check. `pending` holds the current round's items that are not saved yet, so a ticket
    opened mid-round still shows the call that opened it. `memory` is the session
    customer's saved notes, read only by the memory tools. `over_limit_refund_requested` is
    set by the loop when the customer's own messages asked for a refund above the agent's
    limit; it never comes from the model's arguments. `customer_texts` holds what the
    customer typed in this conversation, oldest first, this turn's message included: also
    set by the loop. `earlier_customer_texts` reads what the same customer typed in earlier
    conversations; the service binds it, and it takes no arguments, so no call can ask for
    another customer's. Only these words can give a new postal code.
    """

    customer_id: int
    store: StoreClient
    now: Callable[[], datetime] = field(default=utc_now)
    escalator: Escalator = field(kw_only=True)
    pending: tuple[dict[str, Any], ...] = field(default=(), kw_only=True)
    memory: MemoryAccess = field(default=NO_MEMORY, kw_only=True)
    over_limit_refund_requested: bool = field(default=False, kw_only=True)
    customer_texts: tuple[str, ...] = field(default=(), kw_only=True)
    earlier_customer_texts: Callable[[], Sequence[str]] = field(
        default=no_earlier_texts, kw_only=True
    )


DecisionName = Literal["Allowed", "Denied", "MustEscalate"]
POLICY_ALLOWED_KEY = "policy_allowed_cents"


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    message: str | None = None
    # The policy's decision, for results of a policy check. A separate key rather than a
    # kind of error, so "Allowed" can sit on a successful result too.
    decision: DecisionName | None = None
    # The amount the policy allowed when the store then failed the write. Not a decision,
    # since nothing was done; the handoff summary may still name the amount. Left out of
    # equality: the result means the same failure to the model either way.
    policy_allowed_cents: int | None = field(default=None, compare=False)
    # The notes a search found, so the turn can report which memories it used. Never sent
    # to the model: `data` already holds what the model may read of them.
    notes: tuple[MemoryNote, ...] = field(default=(), compare=False, kw_only=True)

    def to_output(self) -> str:
        """The JSON string sent back to the model as the function call's output."""
        if self.ok:
            payload: dict[str, Any] = {"ok": True, "data": self.data}
        else:
            payload = {"ok": False, "error": self.error, "message": self.message}
        if self.decision is not None:
            payload["decision"] = self.decision
        if self.policy_allowed_cents is not None:
            payload[POLICY_ALLOWED_KEY] = self.policy_allowed_cents
        # No spaces after separators: the context estimate counts every character, and the
        # model reads compact JSON as well as spaced.
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def decision_result(decision: Denied | MustEscalate) -> ToolResult:
    """A policy refusal as the model reads it: the decision, its code and its reason."""
    name: DecisionName = "Denied" if isinstance(decision, Denied) else "MustEscalate"
    return ToolResult(ok=False, error=decision.code, message=decision.reason, decision=name)


Handler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    # True for tools that change an order. run_tool refuses them while a person has the case.
    writes: bool = False

    def definition(self) -> dict[str, Any]:
        """The Responses API function tool. Strict mode makes the model's arguments follow
        the schema; the handlers still validate them, because strict mode is not a promise."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }


def no_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def error_result(error: str, message: str) -> ToolResult:
    return ToolResult(ok=False, error=error, message=message)


# Argument types the write tools share. Strict: "1001", 1001.0 and true are not ids.
OrderId = Annotated[StrictInt, Field(ge=1, le=MAX_DB_INT)]
# NUL cannot be stored in Postgres text, and half of a UTF-16 pair cannot be encoded as
# UTF-8, so either would fail at the store as an error the model cannot act on.
_UNSAFE_TEXT = re.compile(r"[\x00\ud800-\udfff]")


def _reject_unsafe_text(value: str) -> str:
    if _UNSAFE_TEXT.search(value):
        raise ValueError("text must not contain NUL or unpaired surrogates")
    return value


SafeText = Annotated[str, AfterValidator(_reject_unsafe_text)]


def order_facts(order: OrderSummaryView) -> OrderFacts:
    """The fields of a store order that the policy reads."""
    return OrderFacts(
        order_id=order.id,
        customer_id=order.customer_id,
        status=order.status,
        delivered_at=order.delivered_at,
        total_cents=order.total_cents,
        refunded_cents=order.refunded_cents,
    )


# One result for "no such order" and "someone else's order", so the model, and through it
# the customer, cannot tell which order numbers exist.
ORDER_NOT_FOUND = error_result(
    "order_not_found", "No order with that number was found on this customer's account."
)
CUSTOMER_NOT_FOUND = error_result(
    "customer_not_found", "The signed-in customer's account could not be found in the store."
)
# Messages state facts only. What to tell the customer is decided by the system prompt,
# not by data the model reads, which is never a source of instructions.
STORE_UNAVAILABLE = error_result("store_unavailable", "The store could not be reached right now.")
INVALID_ARGUMENTS = error_result(
    "invalid_arguments",
    "The arguments were not one JSON object with exactly the parameters this tool defines.",
)
# Its own code, so the model can recompute the amount rather than retry blindly.
INVALID_AMOUNT = error_result(
    "invalid_amount", "The refund amount was not a whole number of US cents greater than zero."
)
UNKNOWN_TOOL = error_result("unknown_tool", "There is no tool with that name.")
CASE_WITH_HUMAN = error_result(
    "case_with_human",
    "This conversation has been passed to a person who is reviewing the case. Nothing was changed.",
)
TOOL_FAILED = error_result("tool_failed", "The tool failed unexpectedly.")
# One result for "no such note" and "another customer's note", as for orders.
MEMORY_NOT_FOUND = error_result(
    "memory_not_found", "No saved note with that id was found for this customer."
)
# Its own code, not tool_failed: saved notes being out of reach is no reason to hand the
# conversation to a person.
MEMORY_UNAVAILABLE = error_result("memory_unavailable", "Saved notes could not be read right now.")
# Results the loop gives calls it does not run, so every saved call still has an output.
TOOL_NOT_RUN = error_result("not_run", "The tool call was not run.")
TOO_MANY_TOOL_CALLS = error_result(
    "too_many_tool_calls", "Too many tool calls in one step; this call was not run."
)
