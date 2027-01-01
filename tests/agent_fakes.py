"""Fakes for agent tests: a scripted model, a fake store, and a recording sleep and clock.

Nothing here calls a real model or opens a real connection. Model behaviour is measured by
the eval suite, not by these tests.

Agent modules are imported inside the functions that need them, not at the top. The agent
integration conftest imports this file, and a conftest that fails to import stops the whole
test run, store tests included.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import httpx2

if TYPE_CHECKING:
    from agent.llm import (
        EmbeddingResponse,
        HistoryItem,
        ModelCallRecord,
        ModelRequest,
        ModelResponse,
        PermanentModelError,
        TransientModelError,
    )
    from agent.tools.base import (
        EscalationRequest,
        EscalationResult,
        MemoryAccess,
        MemoryNote,
        ToolContext,
    )
    from agent.tools.store_client import StoreClient

FAKE_MODEL = "fake-model"
STORE_BASE_URL = "http://store.test"
# StepClock advances this much per reading, and a model call reads it once before and once
# after, so every recorded call takes exactly this long.
CLOCK_STEP_SECONDS = 0.125
CALL_LATENCY_MS = 125

_ids = itertools.count(1)


def _next_id(prefix: str) -> str:
    return f"{prefix}_{next(_ids)}"


# Model side


# The schema name of the loop's own call that reads a refund request (feature 23).
REFUND_REQUEST = "refund_request"


def refund_answer(
    order_id: object = None, amount: object = None, *, asks: object = True
) -> ModelResponse:
    """The model's answer to the call that reads a refund request."""
    answer = {"asks_for_refund_now": asks, "order_id": order_id, "amount": amount}
    return text_reply(json.dumps(answer), request_id="req_refund")


class ScriptedModel:
    """A ModelClient that returns or raises the scripted steps in order, one per call.

    The call that reads a refund request takes its answer from `refund_answers`, and when
    that is empty it is told that none is asked for, so a test about something else need not
    script it. It is kept in `requests` like any other call, so counts include it.
    """

    def __init__(
        self,
        steps: Iterable[ModelResponse | Exception] = (),
        model: str = FAKE_MODEL,
        *,
        refund_answers: Iterable[ModelResponse | Exception] = (),
    ) -> None:
        self._steps: list[ModelResponse | Exception] = list(steps)
        self._refund_answers: list[ModelResponse | Exception] = list(refund_answers)
        self._model = model
        self.requests: list[ModelRequest] = []
        # Called with each request before its step is returned, so a test can act while
        # the service waits on the model (for example, forget memories mid-extraction).
        self.before_call: Callable[[ModelRequest], None] | None = None

    @property
    def model(self) -> str:
        return self._model

    @property
    def remaining(self) -> int:
        return len(self._steps)

    def extend(self, steps: Iterable[ModelResponse | Exception]) -> None:
        self._steps.extend(steps)

    def create(self, request: ModelRequest) -> ModelResponse:
        # The loop may keep appending to the list it sent, so keep a copy of what this call saw.
        self.requests.append(
            dataclasses.replace(
                request,
                input=copy.deepcopy(list(request.input)),
                tools=copy.deepcopy(list(request.tools)),
            )
        )
        if self.before_call is not None:
            self.before_call(self.requests[-1])
        if (request.text_format or {}).get("name") == REFUND_REQUEST:
            step = (
                self._refund_answers.pop(0) if self._refund_answers else refund_answer(asks=False)
            )
        elif not self._steps:
            raise AssertionError("ScriptedModel was called more times than it was scripted for")
        else:
            step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def transient(error_type: str = "RateLimitError") -> TransientModelError:
    from agent.llm import TransientModelError

    return TransientModelError(error_type)


def permanent(error_type: str = "BadRequestError") -> PermanentModelError:
    from agent.llm import PermanentModelError

    return PermanentModelError(error_type)


def message_item(text: str) -> dict[str, Any]:
    """An assistant message as the Responses API returns it."""
    return {
        "type": "message",
        "id": _next_id("msg"),
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def reasoning_item() -> dict[str, Any]:
    return {
        "type": "reasoning",
        "id": _next_id("rs"),
        "summary": [],
        "encrypted_content": "opaque-reasoning-state",
    }


def function_call_item(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": _next_id("fc"),
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def text_reply(
    text: str,
    *,
    input_tokens: int | None = 100,
    output_tokens: int | None = 20,
    cached_input_tokens: int | None = None,
    request_id: str | None = "req_text",
) -> ModelResponse:
    from agent.llm import ModelResponse

    return ModelResponse(
        text=text,
        tool_calls=[],
        output_items=[message_item(text)] if text else [],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        request_id=request_id,
    )


def tool_request(
    *calls: tuple[str, dict[str, Any] | str],
    call_ids: Sequence[str] | None = None,
    text: str = "",
    reasoning: bool = False,
    input_tokens: int | None = 100,
    output_tokens: int | None = 20,
    cached_input_tokens: int | None = None,
    request_id: str | None = "req_tools",
) -> ModelResponse:
    """A response asking for tools. Arguments given as a dict are JSON-encoded; a string is
    passed through as is, so tests can send malformed arguments."""
    from agent.llm import ModelResponse, ToolCall

    ids = list(call_ids) if call_ids is not None else [_next_id("call") for _ in calls]
    if len(ids) != len(calls):
        raise ValueError("tool_request needs one call id per tool call")
    tool_calls = [
        ToolCall(
            call_id=call_id,
            name=name,
            arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
        )
        for call_id, (name, arguments) in zip(ids, calls, strict=True)
    ]
    items: list[dict[str, Any]] = []
    if reasoning:
        items.append(reasoning_item())
    if text:
        items.append(message_item(text))
    items.extend(function_call_item(c.call_id, c.name, c.arguments) for c in tool_calls)
    return ModelResponse(
        text=text,
        tool_calls=tool_calls,
        output_items=items,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        request_id=request_id,
    )


class RecordingSleep:
    """Stands in for time.sleep: records each backoff instead of waiting."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class StepClock:
    """Stands in for time.perf_counter: each reading is CLOCK_STEP_SECONDS after the last."""

    def __init__(self, step: float = CLOCK_STEP_SECONDS) -> None:
        self._now = 0.0
        self._step = step

    def __call__(self) -> float:
        now = self._now
        self._now += self._step
        return now


class InMemoryRecorder:
    """A TurnRecorder that keeps what the loop saves, batch by batch.

    `purposes` runs alongside `model_calls`: "turn" for the loop's calls, "handoff" for a
    handoff summary call.
    """

    def __init__(self) -> None:
        self.batches: list[list[HistoryItem]] = []
        self.model_calls: list[ModelCallRecord] = []
        self.purposes: list[str] = []

    @property
    def items(self) -> list[HistoryItem]:
        return [item for batch in self.batches for item in batch]

    def add_items(self, items: Sequence[HistoryItem]) -> None:
        self.batches.append(list(items))

    def add_model_call(self, record: ModelCallRecord, purpose: str = "turn") -> None:
        self.model_calls.append(record)
        self.purposes.append(purpose)


# Handoff summaries, as the summary call answers them

# Text no summary may ever contain: tests put it in a customer message and check it never
# reaches a fallback summary.
CUSTOMER_MARKER = "CUSTOMER-TYPED-7f3c"


def summary_data(**overrides: Any) -> dict[str, Any]:
    """A valid model-written handoff summary for customer 1 about their order 1001.

    The model writes only these three sentences; what was checked and tried is built in code
    from the tool results (feature 05 review fix A3).
    """
    data: dict[str, Any] = {
        "customer_goal": "Get money back for a damaged fountain pen on order 1001.",
        "stop_reason": "The refund needs a person's approval.",
        "next_step": "Review the refund request for order 1001.",
    }
    data.update(overrides)
    return data


def summary_reply(**overrides: Any) -> ModelResponse:
    """The summary call's answer: the summary as JSON text, as structured output returns it."""
    return text_reply(json.dumps(summary_data(**overrides)), request_id="req_summary")


class FakeEscalator:
    """An Escalator that records what it is asked and opens a pretend ticket.

    The first escalation "creates" ticket `ticket_id`; any later one, or any while
    `escalated` is set, is "noted". Set `escalate_error` or `is_escalated_error` to make
    those calls raise. `on_escalate` runs at the start of each escalation, so a test can
    look at what was saved by then.
    """

    def __init__(
        self,
        *,
        escalated: bool = False,
        ticket_id: int = 7,
        escalate_error: Exception | None = None,
        is_escalated_error: Exception | None = None,
        on_escalate: Callable[[], None] | None = None,
    ) -> None:
        self.escalated = escalated
        self.ticket_id = ticket_id
        self.escalate_error = escalate_error
        self.is_escalated_error = is_escalated_error
        self.on_escalate = on_escalate
        self.requests: list[EscalationRequest] = []
        self.pendings: list[list[dict[str, Any]]] = []
        self.is_escalated_calls = 0
        self.write_guard_entries = 0

    def is_escalated(self) -> bool:
        self.is_escalated_calls += 1
        if self.is_escalated_error is not None:
            raise self.is_escalated_error
        return self.escalated

    @contextmanager
    def write_guard(self) -> Iterator[bool]:
        """No lock to take in a fake: only the escalated check, counted."""
        self.write_guard_entries += 1
        yield self.is_escalated()

    def escalate(
        self, request: EscalationRequest, pending: Sequence[dict[str, Any]] = ()
    ) -> EscalationResult:
        from agent.tools.base import EscalationResult

        if self.on_escalate is not None:
            self.on_escalate()
        self.requests.append(request)
        self.pendings.append(copy.deepcopy(list(pending)))
        if self.escalate_error is not None:
            raise self.escalate_error
        action: Literal["created", "noted"] = "noted" if self.escalated else "created"
        self.escalated = True
        return EscalationResult(ticket_id=self.ticket_id, action=action)


# Memory side (feature 06)

FAKE_EMBEDDING_MODEL = "fake-embedding-model"
EMBEDDING_DIMENSIONS = 768
# Words that carry no meaning for the hashing embedder, so "The customer lives in Pune" and
# "The customer lives in Berlin" are close (they share "lives") but not identical.
EMBEDDING_STOP_WORDS = frozenset({"the", "customer", "a", "to", "of", "and", "in", "is", "i", "my"})
_WORD = re.compile(r"[a-z0-9]+")


def embedding_tokens(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in EMBEDDING_STOP_WORDS]


def embedding_vector(text: str, dimensions: int = EMBEDDING_DIMENSIONS) -> list[float]:
    """The hashing embedder's vector for `text`: one count per word bucket, L2-normalised.

    Texts that share words have a high cosine similarity; the same text always gives the
    same vector. Text with no meaningful word is the unit vector on the first axis.
    """
    vector = [0.0] * dimensions
    tokens = embedding_tokens(text)
    if not tokens:
        vector[0] = 1.0
        return vector
    for token in tokens:
        bucket = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest(), "big") % dimensions
        vector[bucket] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def vector_literal(vector: Sequence[float]) -> str:
    """A vector as pgvector's text form, for seeding rows with plain SQL."""
    return "[" + ",".join(repr(value) for value in vector) + "]"


class HashingEmbedder:
    """An EmbeddingClient that never calls a model: a deterministic bag of hashed words.

    `requests` keeps the texts of every call, in order, so a test can count embedding calls.
    """

    def __init__(
        self, model: str = FAKE_EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMENSIONS
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self.requests: list[list[str]] = []

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> EmbeddingResponse:
        from agent.llm import EmbeddingResponse

        self.requests.append(list(texts))
        return EmbeddingResponse(
            vectors=[embedding_vector(text, self._dimensions) for text in texts],
            input_tokens=sum(max(len(_WORD.findall(text.lower())), 1) for text in texts),
            request_id="req_embed",
        )


class FailingEmbedder(HashingEmbedder):
    """Raises `error` on every call, or on the first `times` calls and embeds after that."""

    def __init__(self, error: Exception, times: int | None = None) -> None:
        super().__init__()
        self.error = error
        self.times = times
        self.failures = 0

    def embed(self, texts: Sequence[str]) -> EmbeddingResponse:
        if self.times is None or self.failures < self.times:
            self.failures += 1
            self.requests.append(list(texts))
            raise self.error
        return super().embed(texts)


class WrongDimensionEmbedder(HashingEmbedder):
    """Answers with vectors of the wrong length, as a model that ignores `dimensions` would."""

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS - 1) -> None:
        super().__init__(dimensions=dimensions)


def candidate(
    text: str,
    memory_type: str = "preference",
    *,
    about_third_party: bool = False,
    contains_payment_or_password: bool = False,
    evidence: str = "",
) -> dict[str, Any]:
    """One extracted memory exactly as the extraction schema asks the model to write it.

    `evidence` is the store's own words a promise rests on, quoted from the transcript;
    the schema requires it on every candidate, and it may be empty."""
    return {
        "type": memory_type,
        "text": text,
        "about_third_party": about_third_party,
        "contains_payment_or_password": contains_payment_or_password,
        "evidence": evidence,
    }


def extraction_reply(*memories: dict[str, Any]) -> ModelResponse:
    """The extraction call's answer: the candidate memories as structured-output JSON."""
    return text_reply(json.dumps({"memories": list(memories)}), request_id="req_extract")


def decision_reply(action: str, replaces_id: int | None = None) -> ModelResponse:
    """The add/update/skip decision call's answer for one candidate."""
    return text_reply(
        json.dumps({"action": action, "replaces_id": replaces_id}), request_id="req_decide"
    )


def memory_note(
    note_id: int,
    text: str,
    memory_type: str = "preference",
    created_at: datetime | None = None,
) -> MemoryNote:
    from agent.tools.base import MemoryNote

    when = created_at if created_at is not None else datetime(2026, 11, 2, 9, 30, tzinfo=UTC)
    return MemoryNote(id=note_id, type=memory_type, text=text, created_at=when)


class FakeMemoryAccess:
    """A MemoryAccess holding one customer's notes in a list.

    `search` returns every note (or raises `error`); `forget` removes the note with that id,
    or every note for None, and returns how many it removed. Both record what they were
    asked, so a test can see the model never chose the customer.
    """

    def __init__(self, notes: Iterable[MemoryNote] = (), *, error: Exception | None = None) -> None:
        self.notes: list[MemoryNote] = list(notes)
        self.error = error
        self.queries: list[str] = []
        self.forgotten: list[int | None] = []

    def search(self, query: str) -> list[MemoryNote]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return list(self.notes)

    def forget(self, memory_id: int | None) -> int:
        self.forgotten.append(memory_id)
        if self.error is not None:
            raise self.error
        before = len(self.notes)
        self.notes = [n for n in self.notes if memory_id is not None and n.id != memory_id]
        return before - len(self.notes)


# Store side

# Every fake store timestamp is measured back from this moment. Write-tool tests pass it as
# the tool clock, so "delivered 30 days ago" means the same thing on every run.
FAKE_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def _timestamp(days_ago: float) -> str:
    return (FAKE_NOW - timedelta(days=days_ago)).isoformat()


def _address(line1: str) -> dict[str, Any]:
    return {
        "line1": line1,
        "line2": None,
        "city": "Springfield",
        "region": "IL",
        "postal_code": "62701",
        "country": "US",
    }


def customer_body(customer_id: int, name: str, email: str) -> dict[str, Any]:
    """A customer exactly as the store's GET /customers/{id} returns it."""
    return {
        "id": customer_id,
        "name": name,
        "email": email,
        "created_at": _timestamp(400),
        "addresses": [{"id": customer_id, **_address(f"{customer_id} Main St")}],
    }


def order_body(
    order_id: int,
    customer_id: int,
    *,
    product: str,
    total_cents: int,
    status: Literal["placed", "shipped", "delivered", "cancelled"] = "delivered",
    refunded_cents: int = 0,
    delivered_days_ago: float = 5,
) -> dict[str, Any]:
    """An order exactly as the store's GET /orders/{id} returns it.

    A delivered order arrived `delivered_days_ago` days before FAKE_NOW; it was placed five
    days and shipped three days before that.
    """
    shipped = status in ("shipped", "delivered")
    return {
        "id": order_id,
        "customer_id": customer_id,
        "status": status,
        "placed_at": _timestamp(delivered_days_ago + 5),
        "shipped_at": _timestamp(delivered_days_ago + 3) if shipped else None,
        "delivered_at": _timestamp(delivered_days_ago) if status == "delivered" else None,
        "total_cents": total_cents,
        "refunded_cents": refunded_cents,
        "items": [
            {
                "id": order_id,
                "sku": f"SKU-{order_id}",
                "name": product,
                "quantity": 1,
                "unit_price_cents": total_cents,
                "line_total_cents": total_cents,
            }
        ],
        "shipping_address": _address(f"{customer_id} Main St"),
    }


def refund_body(
    refund_id: int,
    order_id: int,
    amount_cents: int,
    *,
    approved_by: Literal["agent", "human"] = "agent",
    days_ago: float = 2,
    reason: str = "Item arrived damaged",
) -> dict[str, Any]:
    """A refund exactly as the store's refund routes return it."""
    return {
        "id": refund_id,
        "order_id": order_id,
        "amount_cents": amount_cents,
        "reason": reason,
        "approved_by": approved_by,
        "created_at": _timestamp(days_ago),
    }


SUMMARY_FIELDS = (
    "id",
    "customer_id",
    "status",
    "placed_at",
    "shipped_at",
    "delivered_at",
    "total_cents",
    "refunded_cents",
)
ADDRESS_FIELDS = ("line1", "line2", "city", "region", "postal_code", "country")

_CUSTOMER_PATH = re.compile(r"/customers/(\d+)")
_ORDERS_PATH = re.compile(r"/customers/(\d+)/orders")
_CUSTOMER_REFUNDS_PATH = re.compile(r"/customers/(\d+)/refunds")
_ORDER_PATH = re.compile(r"/orders/(\d+)")
_ORDER_REFUNDS_PATH = re.compile(r"/orders/(\d+)/refunds")
_SHIPPING_ADDRESS_PATH = re.compile(r"/orders/(\d+)/shipping-address")
_TICKETS_PATH = "/tickets"
_TICKET_PATH = re.compile(r"/tickets/(\d+)")
_TICKET_NOTES_PATH = re.compile(r"/tickets/(\d+)/notes")
_TICKET_REPLIES_PATH = re.compile(r"/tickets/(\d+)/replies")
_TICKET_CLOSE_PATH = re.compile(r"/tickets/(\d+)/close")
_VERIFY_PATHS: dict[str, Literal["customer", "staff"]] = {
    "/auth/customers/verify": "customer",
    "/auth/staff/verify": "staff",
}
TICKET_SUMMARY_FIELDS = (
    "id",
    "customer_id",
    "order_id",
    "status",
    "reason",
    "created_at",
    "updated_at",
    "closed_at",
)
# Sign-in (feature 12). Customers 1 and 2 of the default store can sign in with these;
# customer 50 has no password, as the seed's customers past the demo ones.
CUSTOMER_PASSWORDS: dict[str, str] = {
    "ada@example.com": "ada-password-123",  # gitleaks:allow
    "grace@example.com": "grace-password-456",  # gitleaks:allow
}
STAFF_ACCOUNT: dict[str, Any] = {
    "id": 7,
    "name": "Sam Staff",
    "email": "staff@example.com",
    "password": "staff-password-789",  # gitleaks:allow
}
INVALID_CREDENTIALS = {
    "code": "invalid_credentials",
    "message": "The email or password is not right.",
}
SERVICE_TOKEN_REQUIRED = {
    "code": "service_token_required",
    "message": "This route needs the store's service token.",
}
HANDOFF_FIELDS = frozenset(
    {
        "source",
        "trigger",
        "customer_goal",
        "order_id",
        "checked",
        "tried",
        "stop_reason",
        "next_step",
    }
)
# The triggers the store accepts on a handoff (backend HandoffTrigger). Feature 15 added the
# two the loop opens in code: a policy decision that must escalate, and a customer's request
# for a person.
HANDOFF_TRIGGERS = frozenset(
    {
        "model_requested",
        "tool_failures",
        "round_limit",
        "model_failure",
        "policy_requires_escalation",
        "customer_requested_human",
    }
)
# Names for each route the fake answers, used to make one route fail on its own.
RouteName = Literal[
    "get_customer",
    "list_orders",
    "list_refunds",
    "get_order",
    "get_ticket",
    "create_refund",
    "change_address",
    "create_ticket",
    "add_note",
    "verify_customer",
    "verify_staff",
    "list_tickets",
    "reply_ticket",
    "close_ticket",
]

# The message a fake store conflict carries. It names an order and an amount so a test can
# show the store's own wording never reaches the model.
STORE_CONFLICT_MESSAGE = "Store rule hit on order 4242 for $987.65: call extension 5150."
WriteFailure = Literal["connect", "timeout", "500"]
# The limits of docs/policy.md as every agent refund carries them: $100.00 on one order, two
# refunds in 30 days. Written out rather than read from agent/policy/limits.py, so a changed
# limit fails a test.
AGENT_LIMITS = {"max_cents_per_order": 10_000, "max_refunds_in_window": 2, "window_days": 30}
# What the store accepts as a key, and what the agent makes: a random uuid4 in hex.
_STORE_KEY = re.compile(r"[A-Za-z0-9_-]{16,64}")
_AGENT_KEY = re.compile(r"[0-9a-f]{32}")


def sent_key(body: dict[str, Any]) -> str:
    """The idempotency key in a refund request the agent sent, its format checked."""
    key = body.get("idempotency_key")
    assert isinstance(key, str) and _AGENT_KEY.fullmatch(key), f"no random key in {body}"
    return key


def _error(status: int, code: str, message: str) -> httpx2.Response:
    return httpx2.Response(status, json={"code": code, "message": message})


def _not_found(code: str, message: str) -> httpx2.Response:
    return _error(404, code, message)


def _invalid() -> httpx2.Response:
    return _error(422, "validation_error", "The request body is not valid.")


def _is_text(value: object, max_length: int, *, required: bool = True) -> bool:
    if not isinstance(value, str):
        return False
    return (len(value.strip()) >= 1 or not required) and len(value) <= max_length


def _is_id(value: object) -> bool:
    return type(value) is int and 1 <= value <= 2_147_483_647


def _is_refund_request(body: Any) -> bool:
    """A refund body the store accepts: an agent's needs its limits and a key; a human's
    may not carry limits, and its key is optional."""
    required = {"amount_cents", "reason", "approved_by"}
    if not (
        isinstance(body, dict)
        and required <= set(body) <= required | {"agent_limits", "idempotency_key"}
        and _is_id(body["amount_cents"])
        and _is_text(body["reason"], 500)
    ):
        return False
    limits, key = body.get("agent_limits"), body.get("idempotency_key")
    if key is not None and not (isinstance(key, str) and _STORE_KEY.fullmatch(key)):
        return False
    if body["approved_by"] == "human":
        return limits is None
    return (
        body["approved_by"] == "agent"
        and key is not None
        and isinstance(limits, dict)
        and set(limits) == set(AGENT_LIMITS)
        and all(_is_id(value) for value in limits.values())
    )


@dataclasses.dataclass(frozen=True)
class RecordedRequest:
    method: str
    path: str
    body: Any


class FakeStore:
    """Answers the routes the agent uses the way the store does, error bodies included.

    `requests` keeps every path asked for, in order; `calls` also keeps the method and the
    JSON body. Set `write_conflict` to answer every write with a 409 carrying that code, or
    `write_failure` to make every write fail as a store outage would. Reads still work.
    Set `refund_conflict` to refuse only refunds, as the store does when a limit was reached
    after the agent's check; tickets still open. The fake holds no agent limits of its own:
    the tests against the real store cover those. A refund sent again with its key gets the
    original back, as in the store.
    `failures` makes single routes fail, by route name, as an outage of that kind would.
    `add_reply` and `close_ticket` act as a person working the ticket would.

    Since feature 12 it also answers the sign-in checks (`passwords` maps a customer's email
    to their password; `staff` holds staff accounts with theirs) and the console's ticket
    routes. Set `service_token` to make every route answer 401 without that exact bearer
    token, as the store does; `authorizations` keeps the Authorization header of every
    request, None when there was none.
    """

    def __init__(
        self,
        customers: Sequence[dict[str, Any]],
        orders: Sequence[dict[str, Any]],
        refunds: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.customers = {c["id"]: c for c in customers}
        self.orders = {o["id"]: o for o in orders}
        self.refunds: list[dict[str, Any]] = [dict(r) for r in refunds]
        self.tickets: list[dict[str, Any]] = []
        self.requests: list[str] = []
        self.calls: list[RecordedRequest] = []
        self.write_conflict: str | None = None
        self.refund_conflict: str | None = None
        self.write_failure: WriteFailure | None = None
        self.failures: dict[RouteName, UnavailableKind] = {}
        # The id the next created ticket gets; tests set it to an id no other number in the
        # test can be mistaken for.
        self.next_ticket_id = 1
        # The store refuses notes past this many per ticket with 409 note_limit.
        self.note_limit = 20
        # The store refuses replies past this many per ticket with 409 reply_limit.
        self.reply_limit = 20
        self.passwords: dict[str, str] = {}
        self.staff: list[dict[str, Any]] = []
        self.service_token: str | None = None
        self.authorizations: list[str | None] = []
        # Every refund made with a key: what was asked for, and the refund it made.
        self._keyed_refunds: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self._reply_ids = itertools.count(1)
        self._note_ids = itertools.count(1)
        self.transport = httpx2.MockTransport(self._handle)

    @property
    def writes(self) -> list[RecordedRequest]:
        return [call for call in self.calls if call.method != "GET"]

    def posts_to(self, path: str) -> list[Any]:
        """The bodies of every POST to `path`, in order."""
        return [call.body for call in self.calls if (call.method, call.path) == ("POST", path)]

    def ticket(self, ticket_id: int) -> dict[str, Any]:
        return next(t for t in self.tickets if t["id"] == ticket_id)

    def add_reply(self, ticket_id: int, body: str, at: datetime | None = None) -> dict[str, Any]:
        """A person's reply on the ticket, timed now unless `at` is given."""
        reply = {
            "id": next(self._reply_ids),
            "body": body,
            "created_at": (at or datetime.now(UTC)).isoformat(),
        }
        self.ticket(ticket_id)["replies"].append(reply)
        return reply

    def seed_ticket(self, customer_id: int, summary: str = "Wants a person.") -> int:
        """Open a ticket directly, as another conversation or a person would have; its id."""
        response = self._create_ticket(
            {"customer_id": customer_id, "order_id": None, "reason": "asked", "summary": summary}
        )
        ticket_id: int = response.json()["id"]
        return ticket_id

    def close_ticket(self, ticket_id: int) -> None:
        ticket = self.ticket(ticket_id)
        now = datetime.now(UTC).isoformat()
        ticket.update(status="closed", closed_at=now, updated_at=now)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.requests.append(path)
        self.calls.append(RecordedRequest(request.method, path, body))
        authorization = request.headers.get("authorization")
        self.authorizations.append(authorization)
        if self.service_token is not None and authorization != f"Bearer {self.service_token}":
            return httpx2.Response(
                401, json=SERVICE_TOKEN_REQUIRED, headers={"WWW-Authenticate": "Bearer"}
            )
        route = _route_name(request.method, path)
        if route is not None and route in self.failures:
            return _failing(self.failures[route], request)
        if request.method == "POST" and path in _VERIFY_PATHS:
            return self._verify(_VERIFY_PATHS[path], body)
        if request.method == "GET" and path == _TICKETS_PATH:
            return self._list_tickets(request.url.params.get("status"))
        if request.method == "POST" and (match := _TICKET_REPLIES_PATH.fullmatch(path)):
            return self._reply(int(match.group(1)), body)
        if request.method == "POST" and (match := _TICKET_CLOSE_PATH.fullmatch(path)):
            return self._close(int(match.group(1)))
        if request.method == "GET":
            return self._read(path)
        return self._write(request, path, body)

    # Sign-in and the console's ticket routes

    def _verify(self, role: Literal["customer", "staff"], body: Any) -> httpx2.Response:
        if not (
            isinstance(body, dict)
            and set(body) == {"email", "password"}
            and _is_text(body["email"], 320)
            and _is_text(body["password"], 128)
        ):
            return _invalid()
        email, password = body["email"].strip(), body["password"]
        if role == "customer":
            found = [c for c in self.customers.values() if c["email"] == email]
            if found and self.passwords.get(email) == password:
                return httpx2.Response(
                    200, json={"id": found[0]["id"], "name": found[0]["name"], "role": role}
                )
        else:
            for staff in self.staff:
                if staff["email"] == email and staff["password"] == password:
                    return httpx2.Response(
                        200, json={"id": staff["id"], "name": staff["name"], "role": role}
                    )
        return httpx2.Response(401, json=INVALID_CREDENTIALS)

    def _list_tickets(self, status: str | None) -> httpx2.Response:
        if status not in (None, "open", "closed"):
            return _invalid()
        found = [t for t in self.tickets if status is None or t["status"] == status]
        found.sort(key=lambda t: t["id"], reverse=True)
        return httpx2.Response(200, json=[{k: t[k] for k in TICKET_SUMMARY_FIELDS} for t in found])

    def _reply(self, ticket_id: int, body: Any) -> httpx2.Response:
        found = [t for t in self.tickets if t["id"] == ticket_id]
        if not found:
            return _not_found("ticket_not_found", f"Ticket {ticket_id} does not exist.")
        if not (isinstance(body, dict) and set(body) == {"body"} and _is_text(body["body"], 5000)):
            return _invalid()
        if found[0]["status"] == "closed":
            return _error(409, "ticket_closed", f"Ticket {ticket_id} is closed.")
        if len(found[0]["replies"]) >= self.reply_limit:
            return _error(409, "reply_limit", f"Ticket {ticket_id} has too many replies.")
        self.add_reply(ticket_id, body["body"])
        return httpx2.Response(201, json=found[0])

    def _close(self, ticket_id: int) -> httpx2.Response:
        found = [t for t in self.tickets if t["id"] == ticket_id]
        if not found:
            return _not_found("ticket_not_found", f"Ticket {ticket_id} does not exist.")
        if found[0]["status"] == "open":
            self.close_ticket(ticket_id)
        return httpx2.Response(200, json=found[0])

    def _read(self, path: str) -> httpx2.Response:
        if match := _TICKET_PATH.fullmatch(path):
            return self._get_ticket(int(match.group(1)))
        if match := _ORDERS_PATH.fullmatch(path):
            return self._list_orders(int(match.group(1)))
        if match := _CUSTOMER_REFUNDS_PATH.fullmatch(path):
            return self._list_refunds(int(match.group(1)))
        if match := _CUSTOMER_PATH.fullmatch(path):
            return self._get_customer(int(match.group(1)))
        if match := _ORDER_PATH.fullmatch(path):
            return self._get_order(int(match.group(1)))
        return _not_found("not_found", "No route matches this path.")

    def _write(self, request: httpx2.Request, path: str, body: Any) -> httpx2.Response:
        route = self._write_route(request.method, path)
        if route is None:
            return _error(405, "method_not_allowed", "Method not allowed.")
        if self.write_failure == "connect":
            raise httpx2.ConnectError(TRANSPORT_ERROR_DETAIL, request=request)
        if self.write_failure == "timeout":
            raise httpx2.ReadTimeout(TRANSPORT_ERROR_DETAIL, request=request)
        if self.write_failure == "500":
            return _error(500, "internal_error", "The store had an internal error.")
        if self.write_conflict is not None:
            return _error(409, self.write_conflict, STORE_CONFLICT_MESSAGE)
        return route(body)

    def _write_route(self, method: str, path: str) -> Callable[[Any], httpx2.Response] | None:
        if method == "POST" and (match := _ORDER_REFUNDS_PATH.fullmatch(path)):
            order_id = int(match.group(1))
            return lambda body: self._create_refund(order_id, body)
        if method == "PATCH" and (match := _SHIPPING_ADDRESS_PATH.fullmatch(path)):
            order_id = int(match.group(1))
            return lambda body: self._change_address(order_id, body)
        if method == "POST" and path == _TICKETS_PATH:
            return self._create_ticket
        if method == "POST" and (match := _TICKET_NOTES_PATH.fullmatch(path)):
            ticket_id = int(match.group(1))
            return lambda body: self._add_note(ticket_id, body)
        return None

    # Reads

    def _get_customer(self, customer_id: int) -> httpx2.Response:
        if customer_id not in self.customers:
            return _not_found("customer_not_found", f"Customer {customer_id} does not exist.")
        return httpx2.Response(200, json=self.customers[customer_id])

    def _list_orders(self, customer_id: int) -> httpx2.Response:
        if customer_id not in self.customers:
            return _not_found("customer_not_found", f"Customer {customer_id} does not exist.")
        owned = [o for o in self.orders.values() if o["customer_id"] == customer_id]
        owned.sort(key=lambda o: o["placed_at"], reverse=True)
        return httpx2.Response(200, json=[{k: o[k] for k in SUMMARY_FIELDS} for o in owned])

    def _list_refunds(self, customer_id: int) -> httpx2.Response:
        if customer_id not in self.customers:
            return _not_found("customer_not_found", f"Customer {customer_id} does not exist.")
        owned = [
            r
            for r in self.refunds
            if self.orders.get(r["order_id"], {}).get("customer_id") == customer_id
        ]
        owned.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
        return httpx2.Response(200, json=owned)

    def _get_order(self, order_id: int) -> httpx2.Response:
        if order_id not in self.orders:
            return _not_found("order_not_found", f"Order {order_id} does not exist.")
        return httpx2.Response(200, json=self.orders[order_id])

    def _get_ticket(self, ticket_id: int) -> httpx2.Response:
        found = [t for t in self.tickets if t["id"] == ticket_id]
        if not found:
            return _not_found("ticket_not_found", f"Ticket {ticket_id} does not exist.")
        return httpx2.Response(200, json=found[0])

    # Writes, with the store's own checks and error codes

    def _create_refund(self, order_id: int, body: Any) -> httpx2.Response:
        if order_id not in self.orders:
            return _not_found("order_not_found", f"Order {order_id} does not exist.")
        if not _is_refund_request(body):
            return _invalid()
        key = body.get("idempotency_key")
        details = (order_id, body["amount_cents"], body["reason"].strip(), body["approved_by"])
        if key in self._keyed_refunds:
            original_details, original = self._keyed_refunds[key]
            if details != original_details:
                return _error(409, "idempotency_key_reused", STORE_CONFLICT_MESSAGE)
            return httpx2.Response(201, json=original)
        if self.refund_conflict is not None:
            return _error(409, self.refund_conflict, STORE_CONFLICT_MESSAGE)
        order = self.orders[order_id]
        paid, refunded = order["total_cents"], order["refunded_cents"]
        if order["status"] == "cancelled":
            return _error(409, "order_cancelled", f"Order {order_id} is cancelled.")
        if refunded >= paid:
            return _error(409, "order_fully_refunded", f"Order {order_id} is fully refunded.")
        if body["amount_cents"] > paid - refunded:
            return _error(409, "refund_exceeds_remaining", "The refund exceeds what is left.")
        refund = refund_body(
            len(self.refunds) + 100,
            order_id,
            body["amount_cents"],
            approved_by=body["approved_by"],
            days_ago=0,
            reason=body["reason"].strip(),
        )
        self.refunds.append(refund)
        if key is not None:
            self._keyed_refunds[key] = (details, refund)
        order["refunded_cents"] = refunded + body["amount_cents"]
        return httpx2.Response(201, json=refund)

    def _change_address(self, order_id: int, body: Any) -> httpx2.Response:
        if order_id not in self.orders:
            return _not_found("order_not_found", f"Order {order_id} does not exist.")
        if not (
            isinstance(body, dict)
            and set(body) <= set(ADDRESS_FIELDS)
            and _is_text(body.get("line1"), 200)
            and (body.get("line2") is None or _is_text(body["line2"], 200, required=False))
            and _is_text(body.get("city"), 100)
            and _is_text(body.get("region"), 100)
            and _is_text(body.get("postal_code"), 20)
            and isinstance(body.get("country"), str)
            and re.fullmatch(r"[A-Z]{2}", body["country"]) is not None
        ):
            return _invalid()
        order = self.orders[order_id]
        if order["status"] == "cancelled":
            return _error(409, "order_cancelled", f"Order {order_id} is cancelled.")
        if order["status"] in ("shipped", "delivered"):
            return _error(
                409, "address_change_after_shipping", f"Order {order_id} has already shipped."
            )
        order["shipping_address"] = {field: body.get(field) for field in ADDRESS_FIELDS}
        return httpx2.Response(200, json=order)

    def _create_ticket(self, body: Any) -> httpx2.Response:
        if not (
            isinstance(body, dict)
            and {"customer_id", "reason", "summary"} <= set(body)
            and set(body)
            <= {"customer_id", "order_id", "reason", "summary", "transcript", "handoff"}
            and _is_id(body["customer_id"])
            and (body.get("order_id") is None or _is_id(body["order_id"]))
            and _is_text(body["reason"], 200)
            and _is_text(body["summary"], 5000)
            and isinstance(body.get("transcript", []), list)
            and len(body.get("transcript", [])) <= 500
            and _is_handoff(body.get("handoff"))
        ):
            return _invalid()
        customer_id, order_id = body["customer_id"], body.get("order_id")
        if customer_id not in self.customers:
            return _not_found("customer_not_found", f"Customer {customer_id} does not exist.")
        if order_id is not None and order_id not in self.orders:
            return _not_found("order_not_found", f"Order {order_id} does not exist.")
        if order_id is not None and self.orders[order_id]["customer_id"] != customer_id:
            return _error(409, "order_customer_mismatch", "The order is another customer's.")
        now = _timestamp(0)
        ticket_id = self.next_ticket_id
        self.next_ticket_id += 1
        ticket = {
            "id": ticket_id,
            "customer_id": customer_id,
            "order_id": order_id,
            "status": "open",
            "reason": body["reason"],
            "summary": body["summary"],
            "transcript": body.get("transcript", []),
            "handoff": body.get("handoff"),
            "replies": [],
            "notes": [],
            "created_at": now,
            "updated_at": now,
            "closed_at": None,
        }
        self.tickets.append(ticket)
        return httpx2.Response(201, json=ticket)

    def _add_note(self, ticket_id: int, body: Any) -> httpx2.Response:
        found = [t for t in self.tickets if t["id"] == ticket_id]
        if not found:
            return _not_found("ticket_not_found", f"Ticket {ticket_id} does not exist.")
        if not (isinstance(body, dict) and set(body) == {"body"} and _is_text(body["body"], 5000)):
            return _invalid()
        ticket = found[0]
        if ticket["status"] == "closed":
            return _error(409, "ticket_closed", f"Ticket {ticket_id} is closed.")
        if len(ticket["notes"]) >= self.note_limit:
            return _error(409, "note_limit", f"Ticket {ticket_id} has too many notes.")
        ticket["notes"].append(
            {"id": next(self._note_ids), "body": body["body"], "created_at": _timestamp(0)}
        )
        return httpx2.Response(201, json=ticket)


def _route_name(method: str, path: str) -> RouteName | None:
    if method == "POST" and path in _VERIFY_PATHS:
        return "verify_customer" if _VERIFY_PATHS[path] == "customer" else "verify_staff"
    if method == "GET" and path == _TICKETS_PATH:
        return "list_tickets"
    if method == "POST" and _TICKET_REPLIES_PATH.fullmatch(path):
        return "reply_ticket"
    if method == "POST" and _TICKET_CLOSE_PATH.fullmatch(path):
        return "close_ticket"
    if method == "GET":
        reads: list[tuple[re.Pattern[str], RouteName]] = [
            (_TICKET_PATH, "get_ticket"),
            (_ORDERS_PATH, "list_orders"),
            (_CUSTOMER_REFUNDS_PATH, "list_refunds"),
            (_CUSTOMER_PATH, "get_customer"),
            (_ORDER_PATH, "get_order"),
        ]
        return next((name for pattern, name in reads if pattern.fullmatch(path)), None)
    if method == "POST" and _ORDER_REFUNDS_PATH.fullmatch(path):
        return "create_refund"
    if method == "PATCH" and _SHIPPING_ADDRESS_PATH.fullmatch(path):
        return "change_address"
    if method == "POST" and path == _TICKETS_PATH:
        return "create_ticket"
    if method == "POST" and _TICKET_NOTES_PATH.fullmatch(path):
        return "add_note"
    return None


def _is_handoff(value: object) -> bool:
    """The shape the store accepts for a ticket's structured summary, or no summary."""
    if value is None:
        return True
    return (
        isinstance(value, dict)
        and set(value) == HANDOFF_FIELDS
        and value["source"] in ("model", "fallback")
        and value["trigger"] in HANDOFF_TRIGGERS
        and isinstance(value["checked"], list)
        and isinstance(value["tried"], list)
    )


# The ids mirror the store's seed scenarios: 1001 and 1002 belong to customer 1, 1007 to
# customer 2, and customer 50 has no orders.
OTHER_CUSTOMERS_PRODUCT = "Bluetooth speaker"
OTHER_CUSTOMERS_TOTAL_CENTS = 8000


def default_store() -> FakeStore:
    store = FakeStore(
        customers=[
            customer_body(1, "Ada Lovelace", "ada@example.com"),
            customer_body(2, "Grace Hopper", "grace@example.com"),
            customer_body(50, "Alan Turing", "alan@example.com"),
        ],
        orders=[
            order_body(1001, 1, product="Fountain pen", total_cents=4500),
            order_body(1002, 1, product="Wireless headphones", total_cents=24999, status="shipped"),
            order_body(
                1007,
                2,
                product=OTHER_CUSTOMERS_PRODUCT,
                total_cents=OTHER_CUSTOMERS_TOTAL_CENTS,
                refunded_cents=2000,
            ),
        ],
        refunds=[refund_body(1, 1007, 2000, approved_by="human", days_ago=3)],
    )
    store.passwords = dict(CUSTOMER_PASSWORDS)
    store.staff = [dict(STAFF_ACCOUNT)]
    return store


UnavailableKind = Literal["connect", "timeout", "500", "bad_json"]
# Text the transport errors carry, which must never reach the model.
TRANSPORT_ERROR_DETAIL = "connection refused by store.test:8000"


def _failing(kind: UnavailableKind, request: httpx2.Request) -> httpx2.Response:
    """How a store that is down, slow, broken or answering garbage answers `request`."""
    if kind == "connect":
        raise httpx2.ConnectError(TRANSPORT_ERROR_DETAIL, request=request)
    if kind == "timeout":
        raise httpx2.ReadTimeout(TRANSPORT_ERROR_DETAIL, request=request)
    if kind == "500":
        return httpx2.Response(
            500, json={"code": "internal_error", "message": "The store had an internal error."}
        )
    return httpx2.Response(
        200, content=b"<html>gateway</html>", headers={"content-type": "application/json"}
    )


def unavailable_transport(kind: UnavailableKind) -> httpx2.MockTransport:
    """A transport for a store that is down, slow, broken or answering garbage."""
    return httpx2.MockTransport(lambda request: _failing(kind, request))


class LostAnswers(httpx2.BaseTransport):
    """Passes every request on, and loses the answers to the first refund POSTs: the store
    has committed the refund, and the agent sees `errors`, one per POST, instead.

    `refund_posts` keeps every refund body sent and `committed` the store's status for it,
    lost or not, so a test can show the refund was made before its answer went missing.
    """

    def __init__(
        self,
        forward: Callable[[httpx2.Request], httpx2.Response],
        *errors: type[httpx2.TransportError],
    ) -> None:
        self._forward = forward
        self._errors = list(errors)
        self.refund_posts: list[dict[str, Any]] = []
        self.committed: list[int] = []

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = self._forward(request)
        if request.method != "POST" or not request.url.path.endswith("/refunds"):
            return response
        self.refund_posts.append(json.loads(request.content))
        self.committed.append(response.status_code)
        if self._errors:
            raise self._errors.pop(0)(TRANSPORT_ERROR_DETAIL, request=request)
        return response


def store_client(transport: httpx2.BaseTransport) -> StoreClient:
    from agent.tools.store_client import StoreClient

    return StoreClient(httpx2.Client(transport=transport, base_url=STORE_BASE_URL))


def tool_context(
    customer_id: int,
    transport: httpx2.BaseTransport,
    now: datetime | None = None,
    *,
    escalator: FakeEscalator | None = None,
    memory: MemoryAccess | None = None,
    customer_texts: Sequence[str] = (),
    earlier_customer_texts: Callable[[], Sequence[str]] | None = None,
) -> ToolContext:
    """A context for `customer_id`. Pass `now` to fix the clock the write tools read,
    `escalator` to control the conversation's escalated state (not escalated by default),
    `memory` to give the memory tools a customer's notes (none by default),
    `customer_texts` for what the customer typed in the conversation (nothing by default), and
    `earlier_customer_texts` to read what they typed in earlier ones (nothing by default)."""
    from agent.tools.base import ToolContext

    store = store_client(transport)
    chosen = escalator if escalator is not None else FakeEscalator()
    # Left out unless given, so a context built for the older tools is exactly as before.
    extra: dict[str, Any] = {} if memory is None else {"memory": memory}
    if customer_texts:
        extra["customer_texts"] = tuple(customer_texts)
    if earlier_customer_texts is not None:
        extra["earlier_customer_texts"] = earlier_customer_texts
    if now is None:
        return ToolContext(customer_id=customer_id, store=store, escalator=chosen, **extra)
    moment = now
    return ToolContext(
        customer_id=customer_id, store=store, now=lambda: moment, escalator=chosen, **extra
    )
