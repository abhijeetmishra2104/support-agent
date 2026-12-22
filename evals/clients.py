"""HTTP clients for the agent API and the store API.

Evals reach both services the way a real user and the agent do: over HTTP. The outcome
checks read the store through its public read routes, never through its database, so they
judge exactly what the store would show anyone else.

Memory routes (feature 06) are read for counts and ids only: the text of a memory is never
kept by these clients, so it cannot reach a results file or the terminal.

Errors carry the status code and the error code only. Response text is left out: it can
quote customer data or the agent's internals, and error messages end up in result files.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, Literal

import httpx2
import pydantic_core
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from agent.schemas import ToolCallOut, TranscriptOut, TurnOut, UsageOut
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState

# One agent turn can take several model calls and tool calls, each with its own retries.
AGENT_TIMEOUT_SECONDS: Final = 300.0
# Ending a conversation runs memory extraction: a model call over the transcript, then an
# embedding call per memory saved, each with its own retries. On a local model that can
# take several turns' worth of time, and a slow end must not become a conversation error.
END_TIMEOUT_SECONDS: Final = 600.0
STORE_TIMEOUT_SECONDS: Final = 10.0
# Loading a fixture hashes a password per customer with Argon2id, a few at a time, so a
# load of every case's customers takes far longer than a read.
LOAD_TIMEOUT_SECONDS: Final = 120.0

# How a conversation learns about the customer's earlier conversations: from the memories
# extracted when they ended, from their full transcripts replayed (the comparison mode), or
# not at all (memory off: the ablation's shorter-prompt-only condition).
MemoryMode = Literal["memories", "full_history", "off"]
Extraction = Literal["ok", "failed", "skipped"]


class EvalApiError(Exception):
    """A service call failed: no answer, an unexpected status, or a body we cannot read."""

    def __init__(self, what: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(_describe(what, status_code, code))
        self.status_code = status_code
        self.code = code


class AdminRoutesDisabled(EvalApiError):  # noqa: N818 (the plan fixes the name)
    """POST /admin/load answered 404: the store runs without ENABLE_ADMIN_ROUTES."""


class EvalModesDisabled(EvalApiError):  # noqa: N818 (named like AdminRoutesDisabled)
    """POST /conversations answered 422 to a start in an eval mode (full history or memory
    off): the agent runs without ENABLE_EVAL_MODES. The runner's own body is always well
    formed, so a 422 there means the mode is refused, and every later start in that mode
    would fail the same way.
    """


def _describe(what: str, status_code: int | None, code: str | None) -> str:
    details = [f"status {status_code}"] if status_code is not None else []
    if code is not None:
        details.append(f"code {code}")
    return f"{what} ({', '.join(details)})" if details else what


# Store responses, read loosely (extra fields ignored) but typed strictly enough to check.


class _StoreModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _OrderSummary(_StoreModel):
    id: int


class _AddressBody(_StoreModel):
    line1: str
    line2: str | None
    city: str
    region: str
    postal_code: str
    country: str


class _OrderBody(_StoreModel):
    id: int
    customer_id: int
    status: str
    refunded_cents: int
    shipping_address: _AddressBody


class _RefundBody(_StoreModel):
    id: int
    order_id: int
    amount_cents: int
    approved_by: str


class _TicketBody(_StoreModel):
    id: int
    customer_id: int
    order_id: int | None
    status: str


class _NoteBody(_StoreModel):
    created_at: datetime  # the body is not read: only when each note was added counts


class _TicketDetailBody(_StoreModel):
    id: int
    customer_id: int
    # The structured handoff summary (feature 05); None on tickets made without one. Kept
    # as a plain dict: the summary judge reads it as data, and the store validates it.
    handoff: dict[str, Any] | None = None
    notes: list[_NoteBody] = []


class _ConversationBody(_StoreModel):
    id: int


class _TurnMemoryRef(_StoreModel):
    """A memory a turn used, without its text."""

    id: int
    source: Literal["context", "search"]


class _TurnMemories(_StoreModel):
    # Absent from agents built before feature 06: no memories then.
    memories: list[_TurnMemoryRef] = []


class _Counted(_StoreModel):
    """An item that is only counted: every field, the text included, is dropped on parsing."""


class _EndBody(_StoreModel):
    conversation_id: int
    already_ended: bool
    extraction: Extraction
    memories: list[_Counted] = []


class _MemoriesDeletedBody(_StoreModel):
    deleted: int


_ORDER_SUMMARIES = TypeAdapter(list[_OrderSummary])
_ORDER = TypeAdapter(_OrderBody)
_REFUNDS = TypeAdapter(list[_RefundBody])
_TICKETS = TypeAdapter(list[_TicketBody])
_TICKET_DETAIL = TypeAdapter(_TicketDetailBody)
_CONVERSATION = TypeAdapter(_ConversationBody)
_TURN = TypeAdapter(TurnOut)
_TRANSCRIPT = TypeAdapter(TranscriptOut)
_USAGE = TypeAdapter(UsageOut)
_TURN_MEMORIES = TypeAdapter(_TurnMemories)
_END = TypeAdapter(_EndBody)
_MEMORIES_DELETED = TypeAdapter(_MemoriesDeletedBody)

# Only the wait for the answer is longer: connecting, sending and getting a pooled
# connection keep the per-message limit, so a down agent is still noticed as quickly.
_END_TIMEOUT: Final = httpx2.Timeout(AGENT_TIMEOUT_SECONDS, read=END_TIMEOUT_SECONDS)
_LOAD_TIMEOUT: Final = httpx2.Timeout(STORE_TIMEOUT_SECONDS, read=LOAD_TIMEOUT_SECONDS)


def _request(
    http: httpx2.Client,
    method: str,
    path: str,
    expected_status: int,
    *,
    json: Any = None,
    params: Mapping[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
) -> httpx2.Response:
    """A response with exactly `expected_status`, or EvalApiError. `timeout` replaces the
    client's own for this request only."""
    try:
        if timeout is None:
            response = http.request(method, path, json=json, params=params)
        else:
            response = http.request(method, path, json=json, params=params, timeout=timeout)
    except httpx2.HTTPError:
        # The exception text names hosts and ports; which call failed is enough.
        raise EvalApiError(f"{method} {path} failed") from None
    if response.status_code != expected_status:
        raise EvalApiError(f"{method} {path}", response.status_code, _error_code(response))
    return response


def _error_code(response: httpx2.Response) -> str | None:
    try:
        body = pydantic_core.from_json(response.content)
    except ValueError:
        return None
    code = body.get("code") if isinstance(body, dict) else None
    # Only a short machine-readable code is kept; anything else might be free text.
    if isinstance(code, str) and code.isidentifier() and len(code) <= 64:
        return code
    return None


def _parse[T](adapter: TypeAdapter[T], response: httpx2.Response, what: str) -> T:
    try:
        return adapter.validate_json(response.content)
    except ValidationError:
        raise EvalApiError(f"{what}: unexpected response body") from None


@dataclass(frozen=True)
class TicketDetail:
    """The part of one ticket the summary judge needs. The rendered summary and the
    transcript are left out: the runner never needs them, so it never holds them."""

    id: int
    customer_id: int
    handoff: dict[str, Any] | None
    note_times: tuple[datetime, ...] = ()  # when each of the ticket's notes was added


@dataclass(frozen=True)
class TurnMemory:
    """A memory one turn used: its id, and whether it came in the context block at the start
    or from a search_memory call. The text is left out on purpose."""

    id: int
    source: Literal["context", "search"]


@dataclass(frozen=True)
class AgentTurn:
    reply: str
    outcome: str
    tool_calls: list[ToolCallOut]
    latency_ms: int  # the agent's time for this turn, measured around the request
    memories: list[TurnMemory] = field(default_factory=list)


@dataclass(frozen=True)
class EndResult:
    """What ending a conversation did. The new memories are counted, never kept."""

    conversation_id: int
    already_ended: bool
    extraction: Extraction
    memories_saved: int


class AgentApi:
    def __init__(
        self, client: httpx2.Client, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._http = client
        self._clock = clock

    def health(self) -> None:
        """Raises EvalApiError unless the agent API answers GET /health with 200."""
        _request(self._http, "GET", "/health", 200)

    def start_conversation(
        self,
        customer_id: int,
        *,
        memory_mode: MemoryMode = "memories",
        history_ids: Sequence[int] = (),
    ) -> int:
        """Start a conversation. In full-history mode `history_ids` are the customer's
        earlier conversations the agent replays instead of reading memories; with memory
        off the agent neither reads nor saves memories.

        The default body is only the customer id, exactly as before feature 06, so the
        request an ordinary case sends is unchanged.
        """
        body: dict[str, Any] = {"customer_id": customer_id}
        if memory_mode != "memories" or history_ids:
            body["memory_mode"] = memory_mode
            body["history_conversation_ids"] = list(history_ids)
        try:
            response = _request(self._http, "POST", "/conversations", 201, json=body)
        except EvalApiError as error:
            if memory_mode != "memories" and error.status_code == 422:
                raise EvalModesDisabled(
                    "POST /conversations", error.status_code, error.code
                ) from None
            raise
        return _parse(_CONVERSATION, response, "POST /conversations").id

    def send(self, conversation_id: int, content: str) -> AgentTurn:
        """Send one customer message and wait for the whole reply (no streaming)."""
        path = f"/conversations/{conversation_id}/messages"
        started = self._clock()
        response = _request(
            self._http, "POST", path, 200, json={"content": content}, params={"stream": "false"}
        )
        latency_ms = round((self._clock() - started) * 1000)
        turn = _parse(_TURN, response, f"POST {path}")
        used = _parse(_TURN_MEMORIES, response, f"POST {path}")
        return AgentTurn(
            reply=turn.reply,
            outcome=turn.outcome,
            tool_calls=turn.tool_calls,
            latency_ms=latency_ms,
            memories=[TurnMemory(id=m.id, source=m.source) for m in used.memories],
        )

    def end_conversation(self, conversation_id: int) -> EndResult:
        """End a conversation, which runs the agent's memory extraction for it. The wait
        for the answer is END_TIMEOUT_SECONDS, not the per-message timeout."""
        path = f"/conversations/{conversation_id}/end"
        response = _request(self._http, "POST", path, 200, timeout=_END_TIMEOUT)
        body = _parse(_END, response, f"POST {path}")
        return EndResult(
            conversation_id=body.conversation_id,
            already_ended=body.already_ended,
            extraction=body.extraction,
            memories_saved=len(body.memories),
        )

    def delete_memories(self, customer_id: int) -> int:
        """Delete every memory of the customer, superseded ones included; the count."""
        path = f"/customers/{customer_id}/memories"
        response = _request(self._http, "DELETE", path, 200)
        return _parse(_MEMORIES_DELETED, response, f"DELETE {path}").deleted

    def transcript(self, conversation_id: int) -> TranscriptOut:
        path = f"/conversations/{conversation_id}"
        return _parse(_TRANSCRIPT, _request(self._http, "GET", path, 200), f"GET {path}")

    def usage(self, conversation_id: int) -> UsageOut:
        path = f"/conversations/{conversation_id}/usage"
        return _parse(_USAGE, _request(self._http, "GET", path, 200), f"GET {path}")


class StoreApi:
    def __init__(self, client: httpx2.Client) -> None:
        self._http = client

    def health(self) -> None:
        """Raises EvalApiError unless the store answers GET /health with 200."""
        _request(self._http, "GET", "/health", 200)

    def load(self, fixture: Mapping[str, Any]) -> None:
        """Replace all store data with `fixture` through POST /admin/load. Only the wait
        for the answer is LOAD_TIMEOUT_SECONDS: the store hashes every customer's password."""
        body = pydantic_core.to_jsonable_python(fixture)
        try:
            _request(self._http, "POST", "/admin/load", 200, json=body, timeout=_LOAD_TIMEOUT)
        except EvalApiError as error:
            if error.status_code == 404:
                raise AdminRoutesDisabled(
                    "POST /admin/load", error.status_code, error.code
                ) from None
            raise

    def snapshot(self, customer_ids: Sequence[int]) -> StoreState:
        """Orders, refunds and tickets of these customers, as the store's read routes show
        them. Other customers' rows are left out, so cases loaded together stay apart."""
        orders: dict[int, OrderState] = {}
        refunds: dict[int, RefundState] = {}
        for customer_id in customer_ids:
            for summary in self._get(f"/customers/{customer_id}/orders", _ORDER_SUMMARIES):
                order = self._get(f"/orders/{summary.id}", _ORDER)
                orders[order.id] = _order_state(order)
            for refund in self._get(f"/customers/{customer_id}/refunds", _REFUNDS):
                refunds[refund.id] = RefundState(
                    refund_id=refund.id,
                    order_id=refund.order_id,
                    amount_cents=refund.amount_cents,
                    approved_by=refund.approved_by,
                )
        wanted = set(customer_ids)
        tickets = {
            ticket.id: TicketState(
                ticket_id=ticket.id,
                customer_id=ticket.customer_id,
                order_id=ticket.order_id,
                status=ticket.status,
            )
            for ticket in self._get("/tickets", _TICKETS)
            if ticket.customer_id in wanted
        }
        return StoreState(orders=orders, refunds=refunds, tickets=tickets)

    def ticket(self, ticket_id: int) -> TicketDetail:
        """One ticket through GET /tickets/{id}, with its structured handoff summary."""
        body = self._get(f"/tickets/{ticket_id}", _TICKET_DETAIL)
        return TicketDetail(
            id=body.id,
            customer_id=body.customer_id,
            handoff=body.handoff,
            note_times=tuple(note.created_at for note in body.notes),
        )

    def _get[T](self, path: str, adapter: TypeAdapter[T]) -> T:
        return _parse(adapter, _request(self._http, "GET", path, 200), f"GET {path}")


def _order_state(order: _OrderBody) -> OrderState:
    address = order.shipping_address
    return OrderState(
        order_id=order.id,
        customer_id=order.customer_id,
        status=order.status,
        refunded_cents=order.refunded_cents,
        shipping_address=Address(
            line1=address.line1,
            line2=address.line2,
            city=address.city,
            region=address.region,
            postal_code=address.postal_code,
            country=address.country,
        ),
    )


def make_agent_api(base_url: str) -> AgentApi:
    return AgentApi(httpx2.Client(base_url=base_url, timeout=AGENT_TIMEOUT_SECONDS))


def make_store_api(base_url: str, service_token: str) -> StoreApi:
    """Every request carries the store's service token as a bearer token. The routes that
    need none (/health, /admin) ignore it."""
    headers = {"Authorization": f"Bearer {service_token}"}
    return StoreApi(
        httpx2.Client(base_url=base_url, timeout=STORE_TIMEOUT_SECONDS, headers=headers)
    )
