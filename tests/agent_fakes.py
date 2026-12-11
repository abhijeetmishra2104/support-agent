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
import itertools
import json
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import httpx2

if TYPE_CHECKING:
    from agent.llm import (
        HistoryItem,
        ModelCallRecord,
        ModelRequest,
        ModelResponse,
        PermanentModelError,
        TransientModelError,
    )
    from agent.tools.base import ToolContext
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


class ScriptedModel:
    """A ModelClient that returns or raises the scripted steps in order, one per call."""

    def __init__(
        self, steps: Iterable[ModelResponse | Exception] = (), model: str = FAKE_MODEL
    ) -> None:
        self._steps: list[ModelResponse | Exception] = list(steps)
        self._model = model
        self.requests: list[ModelRequest] = []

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
        if not self._steps:
            raise AssertionError("ScriptedModel was called more times than it was scripted for")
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
    """A TurnRecorder that keeps what the loop saves, batch by batch."""

    def __init__(self) -> None:
        self.batches: list[list[HistoryItem]] = []
        self.model_calls: list[ModelCallRecord] = []

    @property
    def items(self) -> list[HistoryItem]:
        return [item for batch in self.batches for item in batch]

    def add_items(self, items: Sequence[HistoryItem]) -> None:
        self.batches.append(list(items))

    def add_model_call(self, record: ModelCallRecord) -> None:
        self.model_calls.append(record)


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

# The message a fake store conflict carries. It names an order and an amount so a test can
# show the store's own wording never reaches the model.
STORE_CONFLICT_MESSAGE = "Store rule hit on order 4242 for $987.65: call extension 5150."
WriteFailure = Literal["connect", "timeout", "500"]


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


@dataclasses.dataclass(frozen=True)
class RecordedRequest:
    method: str
    path: str
    body: Any


class FakeStore:
    """Answers the routes the tools use the way the store does, error bodies included.

    `requests` keeps every path asked for, in order; `calls` also keeps the method and the
    JSON body. Set `write_conflict` to answer every write with a 409 carrying that code, or
    `write_failure` to make every write fail as a store outage would. Reads still work.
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
        self.write_failure: WriteFailure | None = None
        self.transport = httpx2.MockTransport(self._handle)

    @property
    def writes(self) -> list[RecordedRequest]:
        return [call for call in self.calls if call.method != "GET"]

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.requests.append(path)
        self.calls.append(RecordedRequest(request.method, path, body))
        if request.method == "GET":
            return self._read(path)
        return self._write(request, path, body)

    def _read(self, path: str) -> httpx2.Response:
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

    # Writes, with the store's own checks and error codes

    def _create_refund(self, order_id: int, body: Any) -> httpx2.Response:
        if order_id not in self.orders:
            return _not_found("order_not_found", f"Order {order_id} does not exist.")
        if not (
            isinstance(body, dict)
            and set(body) == {"amount_cents", "reason", "approved_by"}
            and _is_id(body["amount_cents"])
            and _is_text(body["reason"], 500)
            and body["approved_by"] in ("agent", "human")
        ):
            return _invalid()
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
            and set(body) <= {"customer_id", "order_id", "reason", "summary", "transcript"}
            and _is_id(body["customer_id"])
            and (body.get("order_id") is None or _is_id(body["order_id"]))
            and _is_text(body["reason"], 200)
            and _is_text(body["summary"], 5000)
            and isinstance(body.get("transcript", []), list)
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
        ticket = {
            "id": len(self.tickets) + 1,
            "customer_id": customer_id,
            "order_id": order_id,
            "status": "open",
            "reason": body["reason"],
            "summary": body["summary"],
            "transcript": body.get("transcript", []),
            "replies": [],
            "created_at": now,
            "updated_at": now,
            "closed_at": None,
        }
        self.tickets.append(ticket)
        return httpx2.Response(201, json=ticket)


# The ids mirror the store's seed scenarios: 1001 and 1002 belong to customer 1, 1007 to
# customer 2, and customer 50 has no orders.
OTHER_CUSTOMERS_PRODUCT = "Bluetooth speaker"
OTHER_CUSTOMERS_TOTAL_CENTS = 8000


def default_store() -> FakeStore:
    return FakeStore(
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


UnavailableKind = Literal["connect", "timeout", "500", "bad_json"]
# Text the transport errors carry, which must never reach the model.
TRANSPORT_ERROR_DETAIL = "connection refused by store.test:8000"


def unavailable_transport(kind: UnavailableKind) -> httpx2.MockTransport:
    """A transport for a store that is down, slow, broken or answering garbage."""

    def handle(request: httpx2.Request) -> httpx2.Response:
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

    return httpx2.MockTransport(handle)


def store_client(transport: httpx2.BaseTransport) -> StoreClient:
    from agent.tools.store_client import StoreClient

    return StoreClient(httpx2.Client(transport=transport, base_url=STORE_BASE_URL))


def tool_context(
    customer_id: int, transport: httpx2.BaseTransport, now: datetime | None = None
) -> ToolContext:
    """A context for `customer_id`. Pass `now` to fix the clock the write tools read."""
    from agent.tools.base import ToolContext

    store = store_client(transport)
    if now is None:
        return ToolContext(customer_id=customer_id, store=store)
    moment = now
    return ToolContext(customer_id=customer_id, store=store, now=lambda: moment)
