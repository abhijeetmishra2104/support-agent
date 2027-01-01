"""The HTTP client the tools use to read and write the store.

The agent never touches the store's database: everything goes through the store's API.
Failures come back as three exceptions only, so handlers decide what the model is told
without seeing transport details: StoreNotFound (the store answered 404 for the thing
asked about), StoreConflict (the store refused a write under one of its rules or one of the
agent's refund limits, known by its code) and StoreUnavailable (anything else that went
wrong).

The write methods are the only way to reach the store's write routes, and each takes the
policy's Allowed decision, so a write cannot be made without a policy check having passed.
There is deliberately no generic post or patch method.

Every call carries the agent's service token: the store refuses its data routes without
it, so its writes can only come through here. The sign-in checks and the human console's
ticket calls live here too; only the agent's own auth and console routes call them, never a
tool the model can reach.

A read (GET) whose connection broke or could not be made is sent once more, which opens a
fresh connection: a kept-alive connection the store or the network closed between two calls
fails at once on reuse. A read that timed out is not (the store may be busy, and a second
wait doubles the customer's).

A refund is the one write sent once more, after a broken connection or a timeout. The first
request may have reached the store, so both carry the same idempotency key: the store answers
a key it has already saved with the refund it made, and never pays twice. No other write has
a key, so no other write is sent twice. An HTTP error answer is never retried.

Every failed attempt, and every call slower than SLOW_STORE_CALL_MS, writes one log line:
the method, the route with its ids replaced, the error's class and its underlying cause,
whether a new connection was opened, the last connection step reached and the time taken.
Never the host, the port, an id, a header, the token, a body or an exception's message.
"""

import logging
import re
import time
import uuid
from typing import Any, Final, Literal

import httpx2
import pydantic_core
from pydantic import TypeAdapter, ValidationError

from agent.policy.decisions import Action, Allowed
from agent.policy.limits import (
    AGENT_REFUND_LIMIT_CENTS,
    AGENT_REFUNDS_WINDOW_DAYS,
    MAX_AGENT_REFUNDS_IN_WINDOW,
)
from agent.tools.schemas import (
    AccountView,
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
# The failures a read is sent again after: the connection broke or could not be made. The
# timeouts are a separate branch of httpx2's exceptions.
_RETRIED_READ_ERRORS: Final = (
    httpx2.ConnectError,
    httpx2.RemoteProtocolError,
    httpx2.ReadError,
    httpx2.WriteError,
)
# The failures a write that carries an idempotency key is sent again after. A timeout is one
# of them: the store may have saved the write, and asking again is how we find out.
_RETRIED_KEYED_WRITE_ERRORS: Final = (*_RETRIED_READ_ERRORS, httpx2.TimeoutException)
_MAX_ATTEMPTS: Final = 2
# A successful call at least this slow is logged, so a stalling store shows in the log
# before calls start to time out.
SLOW_STORE_CALL_MS: Final = 1_000
# How far down an exception's chain of causes to look; a chain is a handful long.
_MAX_CAUSE_DEPTH: Final = 10
_ID_SEGMENT: Final = re.compile(r"/\d+(?=/|$)")
# httpcore2's trace events for opening a connection.
_CONNECT_EVENTS: Final = ("connection.connect_tcp.", "connection.connect_unix_socket.")
# Every refund the agent writes is recorded as approved by the agent. It is set here, never
# taken from tool arguments, so the model cannot pass a refund off as a human's.
AGENT_APPROVER: Final = "agent"
# The store's 404 codes for a missing customer, order or ticket. A 404 with any other code
# (an unknown route, say, because BACKEND_URL points at the wrong service) is not "not found".
_NOT_FOUND_CODES = frozenset({"customer_not_found", "order_not_found", "ticket_not_found"})
# The 409 codes each write route is known to answer. Any other code is treated as the store
# being unusable rather than passed on, because we cannot say what it means. A refund's
# idempotency_key_reused is left out on purpose: each call makes its own key, so it can only
# mean a bug, and nobody may read it as a rule about the customer's refund.
_REFUND_CONFLICTS = frozenset(
    {
        "order_cancelled",
        "order_fully_refunded",
        "refund_exceeds_remaining",
        "refund_above_agent_limit",
        "agent_refund_limit_reached",
    }
)
_ADDRESS_CONFLICTS = frozenset({"order_cancelled", "address_change_after_shipping"})
_TICKET_CONFLICTS = frozenset({"order_customer_mismatch"})
# note_limit: the store keeps at most 20 notes per ticket.
_NOTE_CONFLICTS = frozenset({"ticket_closed", "note_limit"})
_NO_CONFLICTS: frozenset[str] = frozenset()
# reply_limit: the store keeps at most 20 replies per ticket.
_REPLY_CONFLICTS = frozenset({"ticket_closed", "reply_limit"})
# The one 401 that is an answer rather than a failure: the email or password is wrong.
_INVALID_CREDENTIALS = "invalid_credentials"

logger = logging.getLogger(__name__)

_CUSTOMER = TypeAdapter(CustomerView)
_ORDER_SUMMARIES = TypeAdapter(list[OrderSummaryView])
_ORDER_DETAIL = TypeAdapter(OrderDetailView)
_REFUNDS = TypeAdapter(list[RefundView])
_REFUND = TypeAdapter(RefundView)
_TICKET = TypeAdapter(TicketView)
_TICKET_DETAIL = TypeAdapter(TicketDetailView)
_ACCOUNT = TypeAdapter(AccountView)


class StoreUnavailable(Exception):  # noqa: N818 (the plan fixes the name)
    """The store could not be reached or gave an answer we cannot use."""


class StoreNotFound(Exception):  # noqa: N818
    """The store says the customer or order does not exist."""


class _WrongCredentials(Exception):  # noqa: N818
    """The store says the email or password is wrong; verify_* turns it into None."""


class StoreConflict(Exception):  # noqa: N818
    """The store refused a write under one of its rules, or a refund over the agent's limits.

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

        The body carries the policy's limits, which the store checks again under its lock, and
        a new random key. Both are set here, never taken from tool arguments. The key is made
        once per call and the retry sends the same body, so one call makes at most one refund.
        """
        _require_allowed(allowed, "refund", order_id, amount_cents)
        path = f"/orders/{validate_id(order_id)}/refunds"
        body = {
            "amount_cents": _validate_amount(amount_cents),
            "reason": reason,
            "approved_by": AGENT_APPROVER,
            "agent_limits": {
                "max_cents_per_order": AGENT_REFUND_LIMIT_CENTS,
                "max_refunds_in_window": MAX_AGENT_REFUNDS_IN_WINDOW,
                "window_days": AGENT_REFUNDS_WINDOW_DAYS,
            },
            "idempotency_key": uuid.uuid4().hex,
        }
        response = self._send("POST", path, body, 201, _REFUND_CONFLICTS, keyed=True)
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

    # Sign-in checks: only the agent's auth routes call these.

    def verify_customer(self, email: str, password: str) -> AccountView | None:
        """The customer these credentials belong to, or None when the email or the
        password is wrong (the store does not say which)."""
        return self._verify("/auth/customers/verify", "customer", email, password)

    def verify_staff(self, email: str, password: str) -> AccountView | None:
        """The staff member these credentials belong to, or None when they are wrong."""
        return self._verify("/auth/staff/verify", "staff", email, password)

    # The human console's ticket calls: only the agent's console routes call these, after
    # checking a staff session. The store's JSON is passed through as it is.

    def list_tickets(
        self, *, status: Literal["open", "closed"] | None = None
    ) -> list[dict[str, Any]]:
        """Every ticket, newest first, or only the open or closed ones."""
        params: dict[str, str] | None = None if status is None else {"status": status}
        body = _json(self._send("GET", "/tickets", None, 200, _NO_CONFLICTS, params=params))
        if not isinstance(body, list) or not all(isinstance(item, dict) for item in body):
            raise StoreUnavailable("response did not match the expected shape")
        return body

    def get_ticket_for_staff(self, ticket_id: int) -> dict[str, Any]:
        """Any customer's ticket, with its transcript, replies and notes."""
        return _object(self._fetch(f"/tickets/{validate_id(ticket_id)}"))

    def reply_to_ticket(self, ticket_id: int, *, body: str) -> dict[str, Any]:
        """Add a person's reply, which the customer sees. A closed ticket raises
        StoreConflict("ticket_closed"), a full one StoreConflict("reply_limit"); a missing
        one, StoreNotFound."""
        path = f"/tickets/{validate_id(ticket_id)}/replies"
        return _object(self._send("POST", path, {"body": body}, 201, _REPLY_CONFLICTS))

    def close_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Close the ticket; closing a closed one changes nothing."""
        path = f"/tickets/{validate_id(ticket_id)}/close"
        return _object(self._send("POST", path, None, 200, _NO_CONFLICTS))

    def _verify(
        self, path: str, role: Literal["customer", "staff"], email: str, password: str
    ) -> AccountView | None:
        body = {"email": email, "password": password}
        try:
            response = self._send("POST", path, body, 200, _NO_CONFLICTS, credentials=True)
        except _WrongCredentials:
            return None
        account = _validate(_ACCOUNT, _json(response))
        if account.role != role:
            raise StoreUnavailable("the store verified an account of another role")
        return account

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
        *,
        params: dict[str, str] | None = None,
        credentials: bool = False,
        keyed: bool = False,
    ) -> httpx2.Response:
        """A response with exactly `expected_status`, or one of the three exceptions.

        With `credentials`, a 401 invalid_credentials raises _WrongCredentials instead.
        `keyed` says the body carries an idempotency key, so the write may be sent twice.
        """
        # Exception text is dropped (`from None`): it names hosts and ports, and the
        # handlers only need to know which case happened.
        try:
            response = self._request(method, path, body, params, keyed=keyed)
        except httpx2.HTTPError:
            raise StoreUnavailable("request failed") from None
        if response.status_code == expected_status:
            return response
        code = _error_code(response)
        if response.status_code == 401:
            if credentials and code == _INVALID_CREDENTIALS:
                raise _WrongCredentials()
            # Any other 401 is the store refusing the agent itself: a configuration fault,
            # not something the user did. Logged with the route only: no token, body or ids.
            logger.error(
                "The store refused the agent's service token on %s %s; check that "
                "STORE_SERVICE_TOKEN is the same for both.",
                method,
                _route_template(path),
            )
        if response.status_code == 404 and code in _NOT_FOUND_CODES:
            raise StoreNotFound()
        if response.status_code == 409 and isinstance(code, str) and code in conflicts:
            raise StoreConflict(code)
        # 422 included: our own validation should have caught it, so the store and the
        # agent disagree about the rules, and retrying the same request will not help.
        raise StoreUnavailable(f"status {response.status_code}")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        params: dict[str, str] | None,
        *,
        keyed: bool,
    ) -> httpx2.Response:
        """The store's response, sending a read or a keyed write once more after a failure
        that is safe to repeat (the pool has dropped the failed connection, so the second
        attempt does not reuse it). Each failed attempt and each slow call is logged."""
        retried = _retried_errors(method, keyed)
        attempt = 1
        while True:
            trace = _CallTrace()
            try:
                response = self._http.request(
                    method, path, json=body, params=params, extensions={"trace": trace}
                )
            except httpx2.HTTPError as error:
                retry = attempt < _MAX_ATTEMPTS and isinstance(error, retried)
                _log_failure(method, path, attempt, error, trace, retry=retry)
                if not retry:
                    raise
                attempt += 1
                continue
            if trace.elapsed_ms() >= SLOW_STORE_CALL_MS:
                _log_slow(method, path, attempt, trace)
            return response


class _CallTrace:
    """httpcore2's "trace" extension for one attempt: records each event's name and when it
    happened. The event's details are never read: they hold the host, the port and the
    request's headers."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.events: list[tuple[str, float]] = []

    def __call__(self, event: str, info: dict[str, Any]) -> None:
        self.events.append((event, time.monotonic()))

    def elapsed_ms(self) -> int:
        return round((time.monotonic() - self.started) * 1000)

    def new_connection(self) -> bool:
        return any(name.startswith(_CONNECT_EVENTS) for name, _ in self.events)

    def last_step(self) -> str:
        return self.events[-1][0] if self.events else "none"

    def connect_ms(self) -> str:
        """From the start of opening a connection to the last connection step that
        completed (TCP, or TLS after it); "none" when no connection was opened."""
        opened = [at for name, at in self.events if name.startswith(_CONNECT_EVENTS)]
        done = [
            at
            for name, at in self.events
            if name.startswith("connection.") and name.endswith(".complete")
        ]
        if not opened or not done:
            return "none"
        return str(round((max(done) - min(opened)) * 1000))


def _retried_errors(method: str, keyed: bool) -> tuple[type[httpx2.HTTPError], ...]:
    """The failures after which a request may be sent once more; none for a write without a
    key, because the store could not tell the second request from a new one."""
    if keyed:
        return _RETRIED_KEYED_WRITE_ERRORS
    return _RETRIED_READ_ERRORS if method == "GET" else ()


def _route_template(path: str) -> str:
    """The route with every id replaced: "/customers/1/orders" is "/customers/{id}/orders"."""
    return _ID_SEGMENT.sub("/{id}", path)


def _log_failure(
    method: str,
    path: str,
    attempt: int,
    error: httpx2.HTTPError,
    trace: _CallTrace,
    *,
    retry: bool,
) -> None:
    """One warning for a failed attempt, with class names and counts only."""
    cause = _deepest_cause(error)
    logger.warning(
        "store call failed method=%s route=%s attempt=%d error=%s cause=%s errno=%s "
        "new_connection=%s last_step=%s elapsed_ms=%d retry=%s",
        method,
        _route_template(path),
        attempt,
        type(error).__name__,
        "none" if cause is None else type(cause).__name__,
        _errno(error),
        _flag(trace.new_connection()),
        trace.last_step(),
        trace.elapsed_ms(),
        _flag(retry),
    )


def _log_slow(method: str, path: str, attempt: int, trace: _CallTrace) -> None:
    logger.info(
        "store call slow method=%s route=%s attempt=%d new_connection=%s connect_ms=%s "
        "elapsed_ms=%d",
        method,
        _route_template(path),
        attempt,
        _flag(trace.new_connection()),
        trace.connect_ms(),
        trace.elapsed_ms(),
    )


def _causes(error: BaseException) -> list[BaseException]:
    """The exceptions behind `error`, nearest first, following __cause__ and else
    __context__ (httpx2 raises its own errors from httpcore2's, which wrap the OSError)."""
    chain: list[BaseException] = []
    current = error.__cause__ or error.__context__
    while current is not None and len(chain) < _MAX_CAUSE_DEPTH and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _deepest_cause(error: BaseException) -> BaseException | None:
    chain = _causes(error)
    return chain[-1] if chain else None


def _errno(error: BaseException) -> str:
    """The operating system's error number behind `error`, if any: a number says what went
    wrong (reset, refused, unreachable) without the message, which names the host."""
    for cause in _causes(error):
        if isinstance(cause, OSError) and isinstance(cause.errno, int):
            return str(cause.errno)
    return "none"


def _flag(value: bool) -> str:
    return "true" if value else "false"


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


def _object(response: httpx2.Response) -> dict[str, Any]:
    body = _json(response)
    if not isinstance(body, dict):
        raise StoreUnavailable("response did not match the expected shape")
    return body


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


def make_store_client(base_url: str, service_token: str) -> StoreClient:
    """A client that sends `service_token` as a bearer token on every call."""
    return StoreClient(
        httpx2.Client(
            base_url=base_url,
            timeout=STORE_TIMEOUT_SECONDS,
            headers={"Authorization": f"Bearer {service_token}"},
        )
    )
