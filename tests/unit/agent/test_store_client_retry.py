"""Store calls survive a dropped connection and can be diagnosed from the log (feature 17,
AC6).

During the demo the agent answered 503 store_unavailable for about 40 seconds while the
store was up, and its own logs could not say why. Now a read (GET) whose connection broke
or could not be made is retried once, on a fresh connection; a write is never retried, nor
is a timeout or an HTTP error, so a write is sent exactly once and fails as before. Every
failed attempt, and every call slower than one second, writes one log line with the method,
the route template, the error class and its cause, whether a new connection was opened, the
last connection step reached and the time taken: never the host, the port, an id, a
header, the token, a body or an exception's message.

Most tests use a mock transport that fails on cue and counts the requests. The last ones
use a real socket on 127.0.0.1 whose server answers one request on a kept-alive connection
and closes it on the next without answering, as a stalled peer does.
"""

import json
import logging
import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest

from agent.policy.decisions import Allowed
from agent.tools.schemas import AddressView
from agent.tools.store_client import (
    StoreClient,
    StoreNotFound,
    StoreUnavailable,
    make_store_client,
)
from tests.agent_fakes import (
    STORE_BASE_URL,
    FakeStore,
    customer_body,
    order_body,
)

LOGGER = "agent.tools.store_client"
TOKEN = "store-token-SECRET-7d41"
# Ids that appear nowhere else, so a log line that holds one is easy to catch.
CUSTOMER_ID = 48213
ORDER_ID = 77019
TICKET_ID = 55017
# What the transport errors say: the host, a port and a token-like string.
ERROR_DETAIL = "connection reset by store.internal:8000 tok-ERRDETAIL-93"
BODY_TEXT = "SECRET-BODY-TEXT-5c2e"
HOST = STORE_BASE_URL.removeprefix("http://")

RETRIED = {
    "remote-protocol": httpx2.RemoteProtocolError,
    "connect": httpx2.ConnectError,
    "read": httpx2.ReadError,
    "write": httpx2.WriteError,
}
TIMEOUTS = {
    "read-timeout": httpx2.ReadTimeout,
    "connect-timeout": httpx2.ConnectTimeout,
    "write-timeout": httpx2.WriteTimeout,
    "pool-timeout": httpx2.PoolTimeout,
}


def store() -> FakeStore:
    fake = FakeStore(
        customers=[customer_body(CUSTOMER_ID, "Uma Rao", "uma@example.com")],
        orders=[order_body(ORDER_ID, CUSTOMER_ID, product="Headphones", total_cents=24_999)],
    )
    fake.seed_ticket(CUSTOMER_ID)
    fake.tickets[0]["id"] = TICKET_ID
    return fake


class Flaky:
    """A transport that raises the scripted errors, one per request, then answers as the
    fake store does. `requests` counts every request it saw, failed ones included."""

    def __init__(self, *errors: type[httpx2.TransportError], always: bool = False) -> None:
        self.errors = list(errors)
        self.always = always
        self.store = store()
        self.requests: list[tuple[str, str]] = []
        self.transport = httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append((request.method, request.url.path))
        if self.errors:
            error = self.errors[0] if self.always else self.errors.pop(0)
            raise error(ERROR_DETAIL, request=request)
        return self.store.transport.handle_request(request)


def client_for(transport: httpx2.BaseTransport, monkeypatch: pytest.MonkeyPatch) -> StoreClient:
    """The client the agent builds, with its token, over `transport`."""
    real_client = httpx2.Client

    def pointed(*args: Any, **kwargs: Any) -> httpx2.Client:
        return real_client(*args, **{**kwargs, "transport": transport})

    monkeypatch.setattr(httpx2, "Client", pointed)
    return make_store_client(STORE_BASE_URL, TOKEN)


def refund_allowed() -> Allowed:
    return Allowed(
        code="allowed",
        reason="The request meets every rule.",
        action="refund",
        order_id=ORDER_ID,
        amount_cents=4000,
    )


def address_allowed() -> Allowed:
    return Allowed(
        code="allowed",
        reason="The order has not shipped.",
        action="address",
        order_id=ORDER_ID,
        amount_cents=None,
    )


ADDRESS = AddressView(
    line1="221B Baker Street",
    line2=None,
    city="London",
    region="Greater London",
    postal_code="NW1 6XE",
    country="GB",
)

READS: dict[str, Callable[[StoreClient], object]] = {
    "get_customer": lambda c: c.get_customer(CUSTOMER_ID),
    "list_orders": lambda c: c.list_orders(CUSTOMER_ID),
    "list_refunds": lambda c: c.list_refunds(CUSTOMER_ID),
    "get_order": lambda c: c.get_order(ORDER_ID, owner_id=CUSTOMER_ID),
    "get_ticket": lambda c: c.get_ticket(TICKET_ID, owner_id=CUSTOMER_ID),
    "list_tickets": lambda c: c.list_tickets(status="open"),
    "get_ticket_for_staff": lambda c: c.get_ticket_for_staff(TICKET_ID),
}
WRITES: dict[str, Callable[[StoreClient], object]] = {
    "create_refund": lambda c: c.create_refund(
        ORDER_ID, amount_cents=4000, reason=BODY_TEXT, allowed=refund_allowed()
    ),
    "change_shipping_address": lambda c: c.change_shipping_address(
        ORDER_ID, ADDRESS, allowed=address_allowed()
    ),
    "create_ticket": lambda c: c.create_ticket(
        customer_id=CUSTOMER_ID,
        order_id=ORDER_ID,
        reason="policy_requires_escalation",
        summary=BODY_TEXT,
        handoff={},
        transcript=[],
    ),
    "add_ticket_note": lambda c: c.add_ticket_note(TICKET_ID, body=BODY_TEXT),
    "reply_to_ticket": lambda c: c.reply_to_ticket(TICKET_ID, body=BODY_TEXT),
    "close_ticket": lambda c: c.close_ticket(TICKET_ID),
    "verify_customer": lambda c: c.verify_customer("uma@example.com", BODY_TEXT),
    "verify_staff": lambda c: c.verify_staff("staff@example.com", BODY_TEXT),
}


def store_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == LOGGER]


def failure_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in store_lines(caplog) if "store call failed" in r.getMessage()]


def slow_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in store_lines(caplog) if "store call slow" in r.getMessage()]


def field(record: logging.LogRecord, name: str) -> str:
    message = record.getMessage()
    for part in message.split():
        if part.startswith(f"{name}="):
            return part.removeprefix(f"{name}=")
    raise AssertionError(f"no {name}= in {message!r}")


def assert_nothing_private(record: logging.LogRecord, *extra: str) -> None:
    """No host, port, id, token, body or exception message, in the text or the args."""
    text = record.getMessage() + " " + str(record.args)
    forbidden = [
        HOST,
        "store.internal",
        "8000",
        TOKEN,
        "Bearer",
        "tok-ERRDETAIL",
        ERROR_DETAIL,
        BODY_TEXT,
        str(CUSTOMER_ID),
        str(ORDER_ID),
        str(TICKET_ID),
        "uma@example.com",
        *extra,
    ]
    assert [item for item in forbidden if item in text] == []


# A read whose connection broke is retried once


@pytest.mark.parametrize("error", RETRIED.values(), ids=RETRIED.keys())
@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_a_read_whose_connection_broke_is_retried_once_and_succeeds(
    read: Callable[[StoreClient], object],
    error: type[httpx2.TransportError],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flaky = Flaky(error)
    client = client_for(flaky.transport, monkeypatch)

    result = read(client)

    assert result is not None
    assert len(flaky.requests) == 2
    assert flaky.requests[0] == flaky.requests[1]


def test_the_retried_read_returns_the_stores_data(monkeypatch: pytest.MonkeyPatch) -> None:
    flaky = Flaky(httpx2.RemoteProtocolError)
    client = client_for(flaky.transport, monkeypatch)

    orders = client.list_orders(CUSTOMER_ID)

    assert [order.id for order in orders] == [ORDER_ID]


@pytest.mark.parametrize("error", RETRIED.values(), ids=RETRIED.keys())
def test_a_read_that_fails_twice_is_unavailable_after_exactly_two_requests(
    error: type[httpx2.TransportError], monkeypatch: pytest.MonkeyPatch
) -> None:
    flaky = Flaky(error, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable) as raised:
        client.get_order(ORDER_ID, owner_id=CUSTOMER_ID)

    assert len(flaky.requests) == 2
    assert raised.value.__cause__ is None
    assert ERROR_DETAIL not in str(raised.value)


def test_a_retry_that_times_out_is_not_retried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    flaky = Flaky(httpx2.RemoteProtocolError, httpx2.ReadTimeout)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.get_customer(CUSTOMER_ID)

    assert len(flaky.requests) == 2


# Timeouts and HTTP errors are never retried


@pytest.mark.parametrize("error", TIMEOUTS.values(), ids=TIMEOUTS.keys())
def test_a_read_that_timed_out_is_not_retried(
    error: type[httpx2.TransportError], monkeypatch: pytest.MonkeyPatch
) -> None:
    flaky = Flaky(error)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.get_customer(CUSTOMER_ID)

    assert len(flaky.requests) == 1


@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_read_answered_with_a_server_error_is_not_retried(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        return httpx2.Response(status, json={"code": "internal_error", "message": "x"})

    client = client_for(httpx2.MockTransport(answer), monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.list_orders(CUSTOMER_ID)

    assert len(seen) == 1


def test_a_read_answered_not_found_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    flaky = Flaky()
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreNotFound):
        client.get_order(ORDER_ID + 1, owner_id=CUSTOMER_ID)

    assert len(flaky.requests) == 1


# Writes are sent exactly once


@pytest.mark.parametrize(
    "error",
    [httpx2.RemoteProtocolError, httpx2.ReadError, httpx2.ConnectError, httpx2.WriteError],
    ids=["remote-protocol", "read", "connect", "write"],
)
@pytest.mark.parametrize("write", WRITES.values(), ids=WRITES.keys())
def test_a_write_whose_connection_broke_is_sent_once_and_fails(
    write: Callable[[StoreClient], object],
    error: type[httpx2.TransportError],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flaky = Flaky(error, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable) as raised:
        write(client)

    assert len(flaky.requests) == 1
    assert flaky.requests[0][0] in ("POST", "PATCH")
    assert raised.value.__cause__ is None


@pytest.mark.parametrize("write", WRITES.values(), ids=WRITES.keys())
def test_a_write_that_timed_out_is_sent_once(
    write: Callable[[StoreClient], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    flaky = Flaky(httpx2.ReadTimeout, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        write(client)

    assert len(flaky.requests) == 1


def test_a_write_after_a_read_retry_is_still_sent_once(monkeypatch: pytest.MonkeyPatch) -> None:
    flaky = Flaky(httpx2.ConnectError)
    client = client_for(flaky.transport, monkeypatch)
    client.get_customer(CUSTOMER_ID)  # used the one scripted failure, then succeeded
    flaky.errors = [httpx2.RemoteProtocolError]

    with pytest.raises(StoreUnavailable):
        client.add_ticket_note(TICKET_ID, body=BODY_TEXT)

    assert [method for method, _ in flaky.requests] == ["GET", "GET", "POST"]


# The failure line


def test_a_failed_read_attempt_logs_one_warning_with_the_fields(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    flaky = Flaky(httpx2.RemoteProtocolError)
    client = client_for(flaky.transport, monkeypatch)

    client.list_orders(CUSTOMER_ID)

    [record] = failure_lines(caplog)
    assert record.levelno == logging.WARNING
    assert field(record, "method") == "GET"
    assert field(record, "route") == "/customers/{id}/orders"
    assert field(record, "attempt") == "1"
    assert field(record, "error") == "RemoteProtocolError"
    assert field(record, "retry").lower() == "true"
    for name in ("cause", "errno", "new_connection", "last_step"):
        assert field(record, name)
    assert int(field(record, "elapsed_ms")) >= 0
    assert_nothing_private(record)


def test_two_failed_read_attempts_log_two_lines_the_last_without_retry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    flaky = Flaky(httpx2.ConnectError, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.get_order(ORDER_ID, owner_id=CUSTOMER_ID)

    first, second = failure_lines(caplog)
    assert (field(first, "attempt"), field(first, "retry").lower()) == ("1", "true")
    assert (field(second, "attempt"), field(second, "retry").lower()) == ("2", "false")
    assert field(first, "route") == field(second, "route") == "/orders/{id}"
    assert field(second, "error") == "ConnectError"
    for record in (first, second):
        assert_nothing_private(record)


def test_a_timed_out_read_logs_one_line_without_retry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    flaky = Flaky(httpx2.ReadTimeout)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.get_customer(CUSTOMER_ID)

    [record] = failure_lines(caplog)
    assert field(record, "error") == "ReadTimeout"
    assert field(record, "retry").lower() == "false"
    assert field(record, "route") == "/customers/{id}"
    assert_nothing_private(record)


@pytest.mark.parametrize(
    ("write", "method", "route"),
    [
        (WRITES["create_refund"], "POST", "/orders/{id}/refunds"),
        (WRITES["change_shipping_address"], "PATCH", "/orders/{id}/shipping-address"),
        (WRITES["create_ticket"], "POST", "/tickets"),
        (WRITES["add_ticket_note"], "POST", "/tickets/{id}/notes"),
        (WRITES["reply_to_ticket"], "POST", "/tickets/{id}/replies"),
        (WRITES["close_ticket"], "POST", "/tickets/{id}/close"),
        (WRITES["verify_customer"], "POST", "/auth/customers/verify"),
        (WRITES["verify_staff"], "POST", "/auth/staff/verify"),
    ],
    ids=WRITES.keys(),
)
def test_a_failed_write_logs_its_route_template_without_retry(
    write: Callable[[StoreClient], object],
    method: str,
    route: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    flaky = Flaky(httpx2.RemoteProtocolError, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        write(client)

    [record] = failure_lines(caplog)
    assert field(record, "method") == method
    assert field(record, "route") == route
    assert field(record, "retry").lower() == "false"
    assert_nothing_private(record, "staff@example.com")


def test_the_list_tickets_query_is_not_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    flaky = Flaky(httpx2.ConnectError, always=True)
    client = client_for(flaky.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        client.list_tickets(status="open")

    records = failure_lines(caplog)
    assert len(records) == 2
    for record in records:
        assert field(record, "route") == "/tickets"
        assert "status=open" not in record.getMessage()
        assert "?" not in record.getMessage()


# The refused-token line names the route, not the path with its ids (review fix)


@pytest.mark.parametrize(
    ("read", "route"),
    [
        (READS["get_customer"], "/customers/{id}"),
        (READS["list_orders"], "/customers/{id}/orders"),
        (READS["get_order"], "/orders/{id}"),
        (READS["get_ticket"], "/tickets/{id}"),
    ],
    ids=["get_customer", "list_orders", "get_order", "get_ticket"],
)
def test_a_refused_token_is_logged_with_the_route_template_not_the_ids(
    read: Callable[[StoreClient], object],
    route: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fake = store()
    fake.service_token = "a-different-token-the-store-expects-0000"
    client = client_for(fake.transport, monkeypatch)

    with pytest.raises(StoreUnavailable):
        read(client)

    [record] = [r for r in store_lines(caplog) if r.levelno >= logging.ERROR]
    text = record.getMessage() + " " + str(record.args)
    assert route in text
    assert_nothing_private(record)


def test_a_fast_successful_call_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    client = client_for(Flaky().transport, monkeypatch)

    client.get_customer(CUSTOMER_ID)

    assert [r for r in store_lines(caplog) if "store call" in r.getMessage()] == []


# The slow-call line


def test_the_slow_call_threshold_is_one_second() -> None:
    from agent.tools.store_client import SLOW_STORE_CALL_MS

    assert SLOW_STORE_CALL_MS == 1_000


def test_a_call_slower_than_a_second_logs_one_info_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fake = store()

    def slow(request: httpx2.Request) -> httpx2.Response:
        time.sleep(1.05)
        return fake.transport.handle_request(request)

    client = client_for(httpx2.MockTransport(slow), monkeypatch)

    client.get_order(ORDER_ID, owner_id=CUSTOMER_ID)

    [record] = slow_lines(caplog)
    assert record.levelno == logging.INFO
    assert field(record, "method") == "GET"
    assert field(record, "route") == "/orders/{id}"
    assert field(record, "attempt") == "1"
    assert field(record, "new_connection")
    assert int(field(record, "elapsed_ms")) >= 1_000
    assert failure_lines(caplog) == []
    assert_nothing_private(record)


# A real socket: a kept-alive connection closed by the peer between two calls


class ClosingServer:
    """Answers the first request on each connection, then reads the next one and closes
    the connection without answering. Counts connections and requests."""

    def __init__(self) -> None:
        self.body = json.dumps(customer_body(1, "Uma Rao", "uma@example.com")).encode()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.port: int = self.listener.getsockname()[1]
        self.connections = 0
        self.requests: list[tuple[str, str, bytes]] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self.listener.close()

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            with self._lock:
                self.connections += 1
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection: socket.socket) -> None:
        with connection, connection.makefile("rb") as reader:
            if self._read(reader) is None:
                return
            head = (
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(self.body)}\r\n\r\n"
            )
            connection.sendall(head.encode() + self.body)
            self._read(reader)  # the next request on this connection is never answered

    def _read(self, reader: Any) -> tuple[str, str, bytes] | None:
        line = reader.readline()
        if not line:
            return None
        method, path, _ = line.decode().split(" ", 2)
        length = 0
        while (header := reader.readline()) not in (b"\r\n", b"\n", b""):
            name, _, value = header.decode().partition(":")
            if name.strip().lower() == "content-length":
                length = int(value.strip())
        request = (method, path, reader.read(length) if length else b"")
        with self._lock:
            self.requests.append(request)
        return request

    def wait_for(self, count: int) -> None:
        deadline = time.monotonic() + 2
        while len(self.requests) < count and time.monotonic() < deadline:
            time.sleep(0.01)


@pytest.fixture
def closing_server() -> Iterator[ClosingServer]:
    server = ClosingServer()
    yield server
    server.close()


@pytest.fixture
def socket_client(closing_server: ClosingServer) -> Iterator[StoreClient]:
    http = httpx2.Client(base_url=f"http://127.0.0.1:{closing_server.port}", timeout=5.0)
    yield StoreClient(http)
    http.close()


def test_a_read_on_a_connection_the_peer_closed_succeeds_on_a_new_connection(
    closing_server: ClosingServer,
    socket_client: StoreClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    socket_client.get_customer(1)  # opens the connection the server keeps alive

    customer = socket_client.get_customer(1)

    assert customer.id == 1
    assert closing_server.connections == 2
    assert [(m, p) for m, p, _ in closing_server.requests] == [("GET", "/customers/1")] * 3
    [record] = failure_lines(caplog)
    assert field(record, "attempt") == "1"
    assert field(record, "retry").lower() == "true"
    assert field(record, "route") == "/customers/{id}"
    assert field(record, "error") in {"RemoteProtocolError", "ReadError", "WriteError"}
    # The broken attempt reused the kept-alive connection; the retry opened a new one.
    assert field(record, "new_connection").lower() == "false"
    text = record.getMessage() + " " + str(record.args)
    assert "127.0.0.1" not in text
    assert str(closing_server.port) not in text
    assert "disconnected" not in text.lower()


def test_a_write_on_a_connection_the_peer_closed_is_sent_once_and_fails(
    closing_server: ClosingServer,
    socket_client: StoreClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    socket_client.get_customer(1)

    with pytest.raises(StoreUnavailable):
        socket_client.add_ticket_note(TICKET_ID, body=BODY_TEXT)

    closing_server.wait_for(2)
    posts = [r for r in closing_server.requests if r[0] == "POST"]
    assert len(posts) == 1
    assert BODY_TEXT.encode() in posts[0][2]
    time.sleep(0.1)  # a retry would have opened a second connection by now
    assert closing_server.connections == 1
    [record] = failure_lines(caplog)
    assert field(record, "method") == "POST"
    assert field(record, "route") == "/tickets/{id}/notes"
    assert field(record, "retry").lower() == "false"
    text = record.getMessage() + " " + str(record.args)
    assert BODY_TEXT not in text
    assert str(TICKET_ID) not in text
    assert "127.0.0.1" not in text
