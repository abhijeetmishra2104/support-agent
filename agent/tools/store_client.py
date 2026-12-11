"""The HTTP client the tools use to read and write the store.

The agent never touches the store's database: everything goes through the store's API.
Failures come back as three exceptions only, so handlers decide what the model is told
without seeing transport details: StoreNotFound (the store answered 404 for the thing
asked about), StoreConflict (a write broke one of the store's own rules, known by its code)
and StoreUnavailable (anything else that went wrong).

The write methods are the only way to reach the store's write routes, and each takes the
policy's Allowed decision, so a write cannot be made without a policy check having passed.
There is deliberately no generic post or patch method.
"""

from typing import Any, Final

import httpx2
import pydantic_core
from pydantic import TypeAdapter, ValidationError

from agent.policy.decisions import Action, Allowed
from agent.tools.schemas import (
    AddressView,
    CustomerView,
    OrderDetailView,
    OrderSummaryView,
    RefundView,
    TicketDetailView,
    TicketView,
)

# Postgres INTEGER upper bound: the store answers 422 above it, so it is rejected here first.
MAX_DB_INT = 2_147_483_647
STORE_TIMEOUT_SECONDS = 5.0
# Every refund the agent writes is recorded as approved by the agent. It is set here, never
# taken from tool arguments, so the model cannot pass a refund off as a human's.
AGENT_APPROVER: Final = "agent"
# The store's 404 codes for a missing customer, order or ticket. A 404 with any other code
# (an unknown route, say, because BACKEND_URL points at the wrong service) is not "not found".
_NOT_FOUND_CODES = frozenset({"customer_not_found", "order_not_found", "ticket_not_found"})
# The 409 codes each write route is known to answer. Any other code is treated as the store
# being unusable rather than passed on, because we cannot say what it means.
_REFUND_CONFLICTS = frozenset(
    {"order_cancelled", "order_fully_refunded", "refund_exceeds_remaining"}
)
_ADDRESS_CONFLICTS = frozenset({"order_cancelled", "address_change_after_shipping"})
_TICKET_CONFLICTS = frozenset({"order_customer_mismatch"})
# note_limit: the store keeps at most 20 notes per ticket.
_NOTE_CONFLICTS = frozenset({"ticket_closed", "note_limit"})
_NO_CONFLICTS: frozenset[str] = frozenset()

_CUSTOMER = TypeAdapter(CustomerView)
_ORDER_SUMMARIES = TypeAdapter(list[OrderSummaryView])
_ORDER_DETAIL = TypeAdapter(OrderDetailView)
_REFUNDS = TypeAdapter(list[RefundView])
_REFUND = TypeAdapter(RefundView)
_TICKET = TypeAdapter(TicketView)
_TICKET_DETAIL = TypeAdapter(TicketDetailView)


class StoreUnavailable(Exception):  # noqa: N818 (the plan fixes the name)
    """The store could not be reached or gave an answer we cannot use."""


class StoreNotFound(Exception):  # noqa: N818
    """The store says the customer or order does not exist."""


class StoreConflict(Exception):  # noqa: N818
    """The store refused a write under one of its rules.

    Carries only the store's code, from a fixed list. The store's message is dropped: it is
    text the model would read, and the handlers word the result themselves.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def validate_id(value: object) -> int:
    """Accept only a real int the database can hold; bool, float and str are refused."""
    if type(value) is not int or not 1 <= value <= MAX_DB_INT:
        raise ValueError("an id must be an integer from 1 to 2147483647")
    return value


def _validate_amount(value: object) -> int:
    """A refund amount the store can take: a real int of cents from 1 to INTEGER's maximum."""
    if type(value) is not int or not 1 <= value <= MAX_DB_INT:
        raise ValueError("a refund amount must be a whole number of cents from 1 to 2147483647")
    return value


def _require_allowed(
    allowed: object, action: Action, order_id: int, amount_cents: int | None
) -> None:
    """Refuse a write unless `allowed` is the policy's approval of exactly this write."""
    # The type hint already says Allowed; this also stops a caller that ignores the hints.
    if not isinstance(allowed, Allowed):
        raise TypeError("a store write needs the policy's Allowed decision")
    if (allowed.action, allowed.order_id, allowed.amount_cents) != (
        action,
        order_id,
        amount_cents,
    ):
        raise ValueError("the Allowed decision was made for a different write")


class StoreClient:
    def __init__(self, http: httpx2.Client) -> None:
        self._http = http

    def get_customer(self, customer_id: int) -> CustomerView:
        return self._get(f"/customers/{validate_id(customer_id)}", _CUSTOMER)

    def list_orders(self, customer_id: int) -> list[OrderSummaryView]:
        return self._get(f"/customers/{validate_id(customer_id)}/orders", _ORDER_SUMMARIES)

    def list_refunds(self, customer_id: int) -> list[RefundView]:
        """Every refund on any of the customer's orders."""
        return self._get(f"/customers/{validate_id(customer_id)}/refunds", _REFUNDS)

    def get_order(self, order_id: int, *, owner_id: int) -> OrderDetailView:
        """Read one of `owner_id`'s orders. Someone else's order raises StoreNotFound, the
        same as a missing one.

        The owner is checked before the body is read in full: another customer's order is
        "not found" even when its body would fail validation, so neither its existence nor
        its shape shows through as a different result.
        """
        return self._get_owned(f"/orders/{validate_id(order_id)}", owner_id, _ORDER_DETAIL)

    def get_ticket(self, ticket_id: int, *, owner_id: int) -> TicketDetailView:
        """Read one of `owner_id`'s tickets with its replies. Someone else's ticket raises
        StoreNotFound, the same as a missing one, checked before the body is read in full."""
        return self._get_owned(f"/tickets/{validate_id(ticket_id)}", owner_id, _TICKET_DETAIL)

    def create_refund(
        self, order_id: int, *, amount_cents: int, reason: str, allowed: Allowed
    ) -> RefundView:
        """Refund `amount_cents` on the order, recorded as approved by the agent.

        `allowed` must be the refund policy's approval of this refund: same order, same amount.
        """
        _require_allowed(allowed, "refund", order_id, amount_cents)
        path = f"/orders/{validate_id(order_id)}/refunds"
        body = {
            "amount_cents": _validate_amount(amount_cents),
            "reason": reason,
            "approved_by": AGENT_APPROVER,
        }
        response = self._send("POST", path, body, 201, _REFUND_CONFLICTS)
        return _validate(_REFUND, _json(response))

    def change_shipping_address(
        self, order_id: int, address: AddressView, *, allowed: Allowed
    ) -> OrderDetailView:
        """Change where the order ships. `allowed` must approve an address change on it."""
        _require_allowed(allowed, "address", order_id, None)
        path = f"/orders/{validate_id(order_id)}/shipping-address"
        body = address.model_dump(mode="json")
        response = self._send("PATCH", path, body, 200, _ADDRESS_CONFLICTS)
        return _validate(_ORDER_DETAIL, _json(response))

    def create_ticket(
        self,
        *,
        customer_id: int,
        order_id: int | None,
        reason: str,
        summary: str,
        handoff: dict[str, Any],
        transcript: list[dict[str, Any]],
    ) -> TicketView:
        """Open a ticket for a human, with the structured summary and the transcript.
        Needs no policy decision: it changes no order."""
        body = {
            "customer_id": validate_id(customer_id),
            "order_id": None if order_id is None else validate_id(order_id),
            "reason": reason,
            "summary": summary,
            "handoff": handoff,
            "transcript": transcript,
        }
        response = self._send("POST", "/tickets", body, 201, _TICKET_CONFLICTS)
        return _validate(_TICKET, _json(response))

    def add_ticket_note(self, ticket_id: int, *, body: str) -> TicketView:
        """Add a note for staff to an open ticket. A closed ticket raises
        StoreConflict("ticket_closed"); a missing one, StoreNotFound."""
        path = f"/tickets/{validate_id(ticket_id)}/notes"
        response = self._send("POST", path, {"body": body}, 201, _NOTE_CONFLICTS)
        return _validate(_TICKET, _json(response))

    def _get[T](self, path: str, adapter: TypeAdapter[T]) -> T:
        return _validate(adapter, _json(self._fetch(path)))

    def _get_owned[T](self, path: str, owner_id: int, adapter: TypeAdapter[T]) -> T:
        """Read something that belongs to a customer, refusing anyone else's as not found."""
        validate_id(owner_id)
        body = _json(self._fetch(path))
        if _owner(body) != owner_id:
            raise StoreNotFound()
        return _validate(adapter, body)

    def _fetch(self, path: str) -> httpx2.Response:
        """A 200 response, or StoreNotFound / StoreUnavailable."""
        return self._send("GET", path, None, 200, _NO_CONFLICTS)

    def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        expected_status: int,
        conflicts: frozenset[str],
    ) -> httpx2.Response:
        """A response with exactly `expected_status`, or one of the three exceptions."""
        # Exception text is dropped (`from None`): it names hosts and ports, and the
        # handlers only need to know which case happened.
        try:
            response = self._http.request(method, path, json=body)
        except httpx2.HTTPError:
            raise StoreUnavailable("request failed") from None
        if response.status_code == expected_status:
            return response
        code = _error_code(response)
        if response.status_code == 404 and code in _NOT_FOUND_CODES:
            raise StoreNotFound()
        if response.status_code == 409 and isinstance(code, str) and code in conflicts:
            raise StoreConflict(code)
        # 422 included: our own validation should have caught it, so the store and the
        # agent disagree about the rules, and retrying the same request will not help.
        raise StoreUnavailable(f"status {response.status_code}")


def _json(response: httpx2.Response) -> object:
    try:
        return _parse(response)
    except ValueError:
        raise StoreUnavailable("response was not JSON") from None


def _parse(response: httpx2.Response) -> object:
    """Parse a body as JSON, raising only ValueError.

    pydantic-core's parser (installed with pydantic) is used instead of `response.json()`:
    the stdlib parser raises RecursionError on a deeply nested body, which would escape the
    client's two-exception contract, while this one stops at a fixed depth and reports that,
    like bad UTF-8, as a ValueError. Catching RecursionError instead would mean relying on
    the interpreter's stack limit to bound a parse of untrusted input.
    """
    return pydantic_core.from_json(response.content)


def _owner(body: object) -> int:
    """The body's customer_id, read strictly: true, 1.0 and "1" are not owners."""
    owner = body.get("customer_id") if isinstance(body, dict) else None
    if type(owner) is not int:
        raise StoreUnavailable("response has no readable owner")
    return owner


def _validate[T](adapter: TypeAdapter[T], body: object) -> T:
    try:
        return adapter.validate_python(body)
    except ValidationError:
        raise StoreUnavailable("response did not match the expected shape") from None


def _error_code(response: httpx2.Response) -> object:
    try:
        body = _parse(response)
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


def make_store_client(base_url: str) -> StoreClient:
    return StoreClient(httpx2.Client(base_url=base_url, timeout=STORE_TIMEOUT_SECONDS))
