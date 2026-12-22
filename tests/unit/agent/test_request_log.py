"""The agent's request log line (feature 13, AC5), on the middleware alone.

`agent.middleware.RequestLog` is a plain ASGI middleware, the outermost one. For every HTTP
request it writes exactly one INFO record on the `agent.access` logger, whose message is a
JSON object with exactly five keys:

- `method`: the request method;
- `route`: the route template the router matched (`scope["route"].path`), or null when no
  route matched, so a path typed by the client is never logged;
- `status`: the status of the first `http.response.start`, 500 when the app raised (the
  error is logged, then re-raised), or null when the app sent nothing;
- `duration_ms`: whole milliseconds until the app returned, so a streamed reply counts in
  full;
- `client`: the connection's own address (`scope["client"][0]`), never X-Forwarded-For,
  which the client writes itself.

The raw path, the query string, headers (cookies and tokens among them) and bodies are
never logged. Other scope types (lifespan) pass through without a line. The uvicorn access
log, which prints the full path and query string, is switched off in the agent's image.

The middleware is imported inside each test: it is added by this feature, and a module-level
import error would hide every other test here.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from starlette.routing import Route

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

ACCESS_LOGGER = "agent.access"
FIELDS = {"method", "route", "status", "duration_ms", "client"}
CANARY = "canary-3f9b7e21"
TEMPLATE = "/conversations/{conversation_id}/messages"
CLIENT = ("198.51.100.7", 50123)
FORWARDED = "203.0.113.9"
AGENT_DOCKERFILE = Path(__file__).resolve().parents[3] / "agent" / "Dockerfile"

App = Callable[["Scope", "Receive", "Send"], Awaitable[None]]


@pytest.fixture
def access_log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Every logger at DEBUG, so a line written at any level would be seen."""
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="agent")
    return caplog


def _access_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == ACCESS_LOGGER]


def _only_line(caplog: pytest.LogCaptureFixture) -> dict[str, Any]:
    records = _access_records(caplog)
    assert len(records) == 1, [r.getMessage() for r in records]
    line: dict[str, Any] = json.loads(records[0].getMessage())
    return line


def _everything_logged(caplog: pytest.LogCaptureFixture) -> str:
    formatter = logging.Formatter("%(name)s %(levelname)s %(message)s")
    return "\n".join(
        f"{formatter.format(record)} {record.args!r} {vars(record)!r}" for record in caplog.records
    )


def _scope(
    method: str = "POST",
    path: str = "/conversations/7/messages",
    query: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] | None = CLIENT,
) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query,
        "headers": headers or [(b"host", b"localhost")],
        "client": client,
        "server": ("localhost", 80),
    }


def _route(template: str = TEMPLATE) -> Route:
    async def endpoint(_: Any) -> None:  # never called; the template is what matters
        return None

    return Route(template, endpoint)


def _responding_app(
    status: int = 200, route: Route | None = None, chunks: tuple[bytes, ...] = (b"ok",)
) -> App:
    """An app that matches `route` (as the router does, by writing it into the scope),
    reads the body and answers `status` with `chunks`."""

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if route is not None:
            scope["route"] = route
        while True:
            message = await receive()
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": status, "headers": []})
        for index, chunk in enumerate(chunks):
            more = index < len(chunks) - 1
            await send({"type": "http.response.body", "body": chunk, "more_body": more})

    return app


def _run(app: ASGIApp, scope: dict[str, Any], body: bytes = b"{}") -> list[Message]:
    """Drive the middleware around `app` once; the messages it sent back."""
    from agent.middleware import RequestLog

    sent: list[Message] = []
    pending: list[Message] = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> Message:
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(RequestLog(app)(scope, receive, send))
    return sent


# One line, the five fields


def test_a_request_writes_one_info_line_on_the_access_logger(
    access_log: pytest.LogCaptureFixture,
) -> None:
    _run(_responding_app(route=_route()), _scope())

    records = _access_records(access_log)
    assert len(records) == 1
    assert records[0].levelno == logging.INFO


def test_the_line_is_json_with_exactly_the_five_fields(
    access_log: pytest.LogCaptureFixture,
) -> None:
    _run(_responding_app(status=201, route=_route()), _scope())

    line = _only_line(access_log)
    assert set(line) == FIELDS
    assert line["method"] == "POST"
    assert line["route"] == TEMPLATE
    assert line["status"] == 201
    assert line["client"] == CLIENT[0]


def test_the_duration_is_whole_milliseconds(access_log: pytest.LogCaptureFixture) -> None:
    _run(_responding_app(route=_route()), _scope())

    duration = _only_line(access_log)["duration_ms"]
    assert isinstance(duration, int) and not isinstance(duration, bool)
    assert duration >= 0


def test_the_route_is_null_when_no_route_matched(access_log: pytest.LogCaptureFixture) -> None:
    _run(_responding_app(status=404), _scope(method="GET", path="/no-such/thing"))

    line = _only_line(access_log)
    assert line["route"] is None
    assert line["status"] == 404


def test_the_method_is_logged_as_sent(access_log: pytest.LogCaptureFixture) -> None:
    _run(_responding_app(status=204, route=_route("/things/{thing_id}")), _scope(method="DELETE"))

    line = _only_line(access_log)
    assert (line["method"], line["route"], line["status"]) == ("DELETE", "/things/{thing_id}", 204)


def test_the_app_messages_pass_through_unchanged(access_log: pytest.LogCaptureFixture) -> None:
    sent = _run(_responding_app(status=200, route=_route(), chunks=(b"one", b"two")), _scope())

    assert [message["type"] for message in sent] == [
        "http.response.start",
        "http.response.body",
        "http.response.body",
    ]
    assert sent[0]["status"] == 200
    assert b"".join(message.get("body", b"") for message in sent[1:]) == b"onetwo"


# Failures


def test_an_app_that_raises_is_logged_as_500_and_the_error_is_re_raised(
    access_log: pytest.LogCaptureFixture,
) -> None:
    async def failing(scope: Scope, receive: Receive, send: Send) -> None:
        scope["route"] = _route()
        raise RuntimeError("the app broke")

    with pytest.raises(RuntimeError, match="the app broke"):
        _run(failing, _scope())

    line = _only_line(access_log)
    assert line["status"] == 500
    assert line["route"] == TEMPLATE


def test_the_access_line_does_not_quote_the_error(access_log: pytest.LogCaptureFixture) -> None:
    async def failing(scope: Scope, receive: Receive, send: Send) -> None:
        raise RuntimeError(f"the app broke on {CANARY}")

    with pytest.raises(RuntimeError):
        _run(failing, _scope())

    records = _access_records(access_log)
    assert len(records) == 1
    assert CANARY not in records[0].getMessage()
    assert records[0].exc_info is None


def test_an_app_that_sends_nothing_is_logged_with_a_null_status(
    access_log: pytest.LogCaptureFixture,
) -> None:
    async def silent(scope: Scope, receive: Receive, send: Send) -> None:
        return None

    _run(silent, _scope())

    assert _only_line(access_log)["status"] is None


# Streaming: one line, after the last byte


def test_the_line_is_written_when_the_app_returns_not_at_the_response_start(
    access_log: pytest.LogCaptureFixture,
) -> None:
    lines_during_the_body: list[int] = []

    async def streaming(scope: Scope, receive: Receive, send: Send) -> None:
        scope["route"] = _route()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"event 1", "more_body": True})
        lines_during_the_body.append(len(_access_records(access_log)))
        await send({"type": "http.response.body", "body": b"event 2", "more_body": False})

    _run(streaming, _scope())

    assert lines_during_the_body == [0]
    assert _only_line(access_log)["status"] == 200


def test_the_duration_covers_the_whole_streamed_body(access_log: pytest.LogCaptureFixture) -> None:
    async def slow_stream(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"event 1", "more_body": True})
        await asyncio.sleep(0.05)
        await send({"type": "http.response.body", "body": b"event 2", "more_body": False})

    _run(slow_stream, _scope())

    assert _only_line(access_log)["duration_ms"] >= 50


# The client address


def test_the_client_is_the_connection_address_not_x_forwarded_for(
    access_log: pytest.LogCaptureFixture,
) -> None:
    headers = [(b"host", b"localhost"), (b"x-forwarded-for", FORWARDED.encode())]

    _run(_responding_app(route=_route()), _scope(headers=headers))

    line = _only_line(access_log)
    assert line["client"] == CLIENT[0]
    assert FORWARDED not in _everything_logged(access_log)


def test_a_request_without_a_client_address_is_logged_with_a_null_client(
    access_log: pytest.LogCaptureFixture,
) -> None:
    # A Unix socket connection has no client address.
    _run(_responding_app(route=_route()), _scope(client=None))

    assert _only_line(access_log)["client"] is None


# What is never logged


@pytest.mark.parametrize(
    "where",
    ["path", "query", "cookie", "authorization", "body"],
)
def test_the_request_content_is_never_logged(
    access_log: pytest.LogCaptureFixture, where: str
) -> None:
    path = f"/no-such/{CANARY}" if where == "path" else "/conversations/7/messages"
    query = f"token={CANARY}".encode() if where == "query" else b""
    headers = [(b"host", b"localhost")]
    if where == "cookie":
        headers.append((b"cookie", f"customer_session={CANARY}".encode()))
    if where == "authorization":
        headers.append((b"authorization", f"Bearer {CANARY}".encode()))
    body = json.dumps({"content": CANARY}).encode() if where == "body" else b"{}"
    route = None if where == "path" else _route()

    _run(_responding_app(route=route), _scope(path=path, query=query, headers=headers), body)

    assert len(_access_records(access_log)) == 1
    assert CANARY not in _everything_logged(access_log)


def test_other_scope_types_pass_through_without_a_line(
    access_log: pytest.LogCaptureFixture,
) -> None:
    from agent.middleware import RequestLog

    seen: list[str] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope["type"])

    async def receive() -> Message:
        return {"type": "lifespan.startup"}

    async def send(_: Message) -> None:
        return None

    asyncio.run(RequestLog(app)({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send))

    assert seen == ["lifespan"]
    assert _access_records(access_log) == []


# The server's own access log, which would print the path and query string, is off


def test_the_agent_image_turns_the_uvicorn_access_log_off() -> None:
    commands = [
        line
        for line in AGENT_DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if line.startswith("CMD") and "uvicorn" in line
    ]

    assert len(commands) == 1
    assert "--no-access-log" in commands[0]
