"""HTTP clients for the agent API and the store API.

Evals reach both services the way a real user and the agent do: over HTTP. The outcome
checks read the store through its public read routes, never through its database, so they
judge exactly what the store would show anyone else.

Errors carry the status code and the error code only. Response text is left out: it can
quote customer data or the agent's internals, and error messages end up in result files.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

import httpx2
import pydantic_core
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from agent.schemas import ToolCallOut, TranscriptOut, TurnOut, UsageOut
from evals.checks.state import Address, OrderState, RefundState, StoreState, TicketState

# One agent turn can take several model calls and tool calls, each with its own retries.
AGENT_TIMEOUT_SECONDS: Final = 300.0
STORE_TIMEOUT_SECONDS: Final = 10.0


class EvalApiError(Exception):
    """A service call failed: no answer, an unexpected status, or a body we cannot read."""

    def __init__(self, what: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(_describe(what, status_code, code))
        self.status_code = status_code
        self.code = code


class AdminRoutesDisabled(EvalApiError):  # noqa: N818 (the plan fixes the name)
    """POST /admin/load answered 404: the store runs without ENABLE_ADMIN_ROUTES."""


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


_ORDER_SUMMARIES = TypeAdapter(list[_OrderSummary])
_ORDER = TypeAdapter(_OrderBody)
_REFUNDS = TypeAdapter(list[_RefundBody])
_TICKETS = TypeAdapter(list[_TicketBody])
_TICKET_DETAIL = TypeAdapter(_TicketDetailBody)
_CONVERSATION = TypeAdapter(_ConversationBody)
_TURN = TypeAdapter(TurnOut)
_TRANSCRIPT = TypeAdapter(TranscriptOut)
_USAGE = TypeAdapter(UsageOut)


def _request(
    http: httpx2.Client,
    method: str,
    path: str,
    expected_status: int,
    *,
    json: Any = None,
    params: Mapping[str, str] | None = None,
) -> httpx2.Response:
    """A response with exactly `expected_status`, or EvalApiError."""
    try:
        response = http.request(method, path, json=json, params=params)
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
class AgentTurn:
    reply: str
    outcome: str
    tool_calls: list[ToolCallOut]
    latency_ms: int  # the agent's time for this turn, measured around the request


class AgentApi:
    def __init__(
        self, client: httpx2.Client, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._http = client
        self._clock = clock

    def health(self) -> None:
        """Raises EvalApiError unless the agent API answers GET /health with 200."""
        _request(self._http, "GET", "/health", 200)

    def start_conversation(self, customer_id: int) -> int:
        response = _request(
            self._http, "POST", "/conversations", 201, json={"customer_id": customer_id}
        )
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
        return AgentTurn(
            reply=turn.reply,
            outcome=turn.outcome,
            tool_calls=turn.tool_calls,
            latency_ms=latency_ms,
        )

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
        """Replace all store data with `fixture` through POST /admin/load."""
        body = pydantic_core.to_jsonable_python(fixture)
        try:
            _request(self._http, "POST", "/admin/load", 200, json=body)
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


def make_store_api(base_url: str) -> StoreApi:
    return StoreApi(httpx2.Client(base_url=base_url, timeout=STORE_TIMEOUT_SECONDS))
