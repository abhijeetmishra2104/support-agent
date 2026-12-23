"""`GET /admin/usage`: the staff usage summary (feature 13, AC4: "refuses a non-staff session
and returns the listed figures; its cost figure matches the spending guard's for the same
day").

Only a staff session gets the summary; anything else is 401 not_signed_in, and that refusal
is not itself counted. The body is aggregates only, never cached (Cache-Control: no-store),
and the route is not rate limited. It has two windows, `today` (from UTC midnight) and
`last_7_days` (from UTC midnight six days ago), each with:

- conversations_started: conversations created in the window;
- messages: the customers' messages only (kind "user");
- model_calls: every attempt in model_calls, failed ones included, and model_errors, the
  failed ones (status "error");
- cost_usd: those calls priced as the spending guard prices them, or null when a model with
  tokens has no price;
- refused_rate_limit and refused_spending_limit: requests answered 429 by any rate limit,
  and 503 demo_paused, counted in memory per UTC day;
- tickets_opened: conversation_tickets rows created in the window.

The summary is computed at most once every 15 seconds per app: every staff member sees the
same aggregates, so a second request within 15 seconds of the one that computed it gets the
same body, `generated_at` included, without querying the database again; a request 15
seconds or more later computes it afresh. The window is measured on the service's clock.
Each app starts with nothing cached.

`daily_limit` is null without a limit; otherwise the limit, the cost used today (the same
number as today's cost_usd and as `cost_since` over the guard's prices), the fraction used
and whether the demo is paused (cost strictly over the limit, or unknown). The counters
start from zero when the app is created; `refusal_counts_since` and `refusal_counts_note`
say so.

The service is the real one over the test database, with a scripted model, a fake store,
its own price tables and a fixed clock in 2030, so the rows the routes themselves write
(stamped with the real time) fall outside both windows and only the rows written here
count.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from agent.config import AgentSettings
from tests.agent_fakes import (
    CUSTOMER_PASSWORDS,
    FAKE_EMBEDDING_MODEL,
    FAKE_MODEL,
    FakeStore,
    HashingEmbedder,
    RecordingSleep,
    ScriptedModel,
    text_reply,
)
from tests.agent_sessions import (
    STAFF_COOKIE_NAME,
    STAFF_NAME,
    TEST_SESSION_SECRET,
    session_token,
    signed_in_as,
    signed_in_as_staff,
    signed_out,
)
from tests.integration.agent.conftest import AGENT_BASE_URL, build_agent_service

if TYPE_CHECKING:
    from agent.spending import Price

NOW = datetime(2030, 6, 15, 18, 30, 0, tzinfo=UTC)
TODAY = datetime(2030, 6, 15, tzinfo=UTC)
WEEK_START = TODAY - timedelta(days=6)
EARLIER_TODAY = TODAY + timedelta(hours=9)
EARLIER_THIS_WEEK = TODAY - timedelta(days=3)
LONG_AGO = datetime(2029, 1, 1, tzinfo=UTC)
ONE_SECOND = timedelta(seconds=1)
MILLION = 1_000_000
NOT_STREAMED = {"stream": "false"}
NOT_SIGNED_IN = {"code": "not_signed_in", "message": "Please sign in."}
SUMMARY_FIELDS = {
    "generated_at",
    "today",
    "last_7_days",
    "daily_limit",
    "refusal_counts_since",
    "refusal_counts_note",
}
WINDOW_FIELDS = {
    "since",
    "conversations_started",
    "messages",
    "model_calls",
    "model_errors",
    "cost_usd",
    "refused_rate_limit",
    "refused_spending_limit",
    "tickets_opened",
}
COUNT_FIELDS = WINDOW_FIELDS - {"since", "cost_usd"}
LIMIT_FIELDS = {"limit_usd", "used_usd", "used_fraction", "paused"}
CANARY = "canary-82be41f0"
UNLISTED_CUSTOMER_ID = 918_273
LEAKY_ERROR_TYPE = "CanaryLeakError"
LEAKY_REQUEST_ID = "req-canary-5521"
CACHE_WINDOW = timedelta(seconds=15)
JUST_UNDER_THE_CACHE_WINDOW = CACHE_WINDOW - timedelta(microseconds=1)
USAGE_TABLES = ("conversations", "messages", "model_calls", "conversation_tickets")


def _prices(paid_input: float = 1.0) -> dict[str, Price]:
    from agent.spending import Price

    return {
        "paid-model": Price(input=paid_input, cached_input=paid_input / 2, output=2 * paid_input),
        "free-model": Price(input=0, cached_input=0, output=0),
        FAKE_MODEL: Price(input=0, cached_input=0, output=0),
        FAKE_EMBEDDING_MODEL: Price(input=0, cached_input=0, output=0),
    }


class UsageClientFactory(Protocol):
    def __call__(
        self,
        *,
        limit_usd: float | None = None,
        guard_prices: Mapping[str, Price] | None = None,
        service_prices: Mapping[str, Price] | None = None,
        message_limit: int | None = None,
        login_limit: int | None = None,
        production: bool = False,
        clock: Callable[[], datetime] | None = None,
    ) -> TestClient: ...


@pytest.fixture
def usage_client(
    agent_settings: AgentSettings,
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    model_sleep: RecordingSleep,
    hashing_embedder: HashingEmbedder,
) -> Iterator[UsageClientFactory]:
    """An agent API over the real service with a fixed clock, its own price tables, a
    spending guard (or none) and rate limits (or none). Each call is a fresh app, as after a
    restart; the database is shared. `clock` replaces the fixed NOW."""
    from agent.api import create_app
    from agent.spending import SpendingGuard

    with ExitStack() as stack:

        def build(
            *,
            limit_usd: float | None = None,
            guard_prices: Mapping[str, Price] | None = None,
            service_prices: Mapping[str, Price] | None = None,
            message_limit: int | None = None,
            login_limit: int | None = None,
            production: bool = False,
            clock: Callable[[], datetime] | None = None,
        ) -> TestClient:
            service = build_agent_service(
                agent_sessions, scripted_model, fake_store.transport, model_sleep, hashing_embedder
            )
            guard = (
                None
                if limit_usd is None
                else SpendingGuard(
                    limit_usd=limit_usd,
                    prices=guard_prices if guard_prices is not None else _prices(),
                )
            )
            service = dataclasses.replace(
                service,
                spending=guard,
                now=clock if clock is not None else (lambda: NOW),
                prices=service_prices if service_prices is not None else _prices(),
            )
            settings = dataclasses.replace(
                agent_settings,
                message_rate_limit_per_minute=message_limit,
                login_rate_limit_per_minute=login_limit,
                production=production,
            )
            client = TestClient(create_app(settings, service=service), base_url=AGENT_BASE_URL)
            return stack.enter_context(client)

        yield build


def _get_usage(client: TestClient) -> httpx2.Response:
    return client.get("/admin/usage")


def _summary(client: TestClient) -> dict[str, Any]:
    response = _get_usage(signed_in_as_staff(client))
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _instant(value: str) -> datetime:
    return datetime.fromisoformat(value)


# Rows written straight into the agent database


def _conversation(engine: Engine, at: datetime, customer_id: int = 1) -> int:
    with engine.begin() as connection:
        conversation_id: int = connection.execute(
            text(
                "INSERT INTO conversations (customer_id, created_at) VALUES (:customer_id, :at) "
                "RETURNING id"
            ),
            {"customer_id": customer_id, "at": at},
        ).scalar_one()
    return conversation_id


def _host(engine: Engine) -> int:
    """A conversation started long ago, outside both windows, to hang other rows on."""
    return _conversation(engine, LONG_AGO)


def _message(
    engine: Engine, conversation_id: int, at: datetime, kind: str = "user", content: str = "Hi"
) -> None:
    item = {"type": "message", "role": "user", "content": content}
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, kind, item, created_at) "
                "VALUES (:conversation_id, :kind, CAST(:item AS jsonb), :at)"
            ),
            {"conversation_id": conversation_id, "kind": kind, "item": json.dumps(item), "at": at},
        )


def _call(
    engine: Engine,
    conversation_id: int,
    at: datetime,
    *,
    model: str = "paid-model",
    status: str = "ok",
    input_tokens: int | None = 0,
    cached_input_tokens: int | None = 0,
    output_tokens: int | None = 0,
    error_type: str | None = None,
    request_id: str | None = None,
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO model_calls (conversation_id, model, attempt, status, error_type, "
                "input_tokens, output_tokens, cached_input_tokens, latency_ms, request_id, "
                "purpose, created_at) VALUES (:conversation_id, :model, 1, :status, "
                ":error_type, :input_tokens, :output_tokens, :cached_input_tokens, 100, "
                ":request_id, 'turn', :at)"
            ),
            {
                "conversation_id": conversation_id,
                "model": model,
                "status": status,
                "error_type": error_type,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens": cached_input_tokens,
                "request_id": request_id,
                "at": at,
            },
        )


def _failed_call(
    engine: Engine, conversation_id: int, at: datetime, model: str = "paid-model"
) -> None:
    _call(
        engine,
        conversation_id,
        at,
        model=model,
        status="error",
        input_tokens=None,
        cached_input_tokens=None,
        output_tokens=None,
        error_type="APITimeoutError",
    )


# Store ticket ids are unique; any value works, as the agent never asks the store here.
_next_ticket_id = itertools.count(7000)


def _ticket(
    engine: Engine, conversation_id: int, at: datetime, closed_at: datetime | None = None
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversation_tickets (conversation_id, ticket_id, created_at, "
                "closed_at) VALUES (:conversation_id, :ticket_id, :at, :closed_at)"
            ),
            {
                "conversation_id": conversation_id,
                "ticket_id": next(_next_ticket_id),
                "at": at,
                "closed_at": closed_at,
            },
        )


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = signed_in_as(client, customer_id).post("/conversations", json={})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _send(
    client: TestClient, conversation_id: int, content: str = "Where is my order?"
) -> httpx2.Response:
    return client.post(
        f"/conversations/{conversation_id}/messages",
        params=NOT_STREAMED,
        json={"content": content},
    )


def _guard_cost_today(sessions: sessionmaker[Session], prices: Mapping[str, Price]) -> float:
    from agent.spending import cost_since, start_of_utc_day

    with sessions() as session:
        return cost_since(session, start_of_utc_day(NOW), prices)


# Nobody but staff


def _expired_staff_token() -> str:
    from agent.auth import SESSION_TTL_SECONDS, Account, SessionSigner

    return SessionSigner(
        TEST_SESSION_SECRET, clock=lambda: time.time() - SESSION_TTL_SECONDS - 60
    ).issue(Account(id=1, name=STAFF_NAME, role="staff"))


def _forged_staff_token() -> str:
    from agent.auth import Account, SessionSigner

    return SessionSigner("not-the-agents-secret-0123456789abcdefghij").issue(
        Account(id=1, name=STAFF_NAME, role="staff")
    )


def _tampered_staff_token(client: TestClient) -> str:
    token = session_token(client, 1, role="staff", name=STAFF_NAME)
    return token[:-1] + ("A" if token[-1] != "A" else "B")


def _as_nobody(client: TestClient) -> None:
    signed_out(client)


def _as_customer(client: TestClient) -> None:
    signed_in_as(client, 1)


def _customer_token_as_staff(client: TestClient) -> None:
    client.cookies.set(STAFF_COOKIE_NAME, session_token(client, 1))


def _tampered(client: TestClient) -> None:
    client.cookies.set(STAFF_COOKIE_NAME, _tampered_staff_token(client))


def _expired(client: TestClient) -> None:
    client.cookies.set(STAFF_COOKIE_NAME, _expired_staff_token())


def _forged(client: TestClient) -> None:
    client.cookies.set(STAFF_COOKIE_NAME, _forged_staff_token())


NOT_STAFF = {
    "no_cookie": _as_nobody,
    "customer_cookie": _as_customer,
    "customer_token_under_the_staff_name": _customer_token_as_staff,
    "tampered_staff_cookie": _tampered,
    "expired_staff_cookie": _expired,
    "staff_cookie_from_another_secret": _forged,
}


@pytest.mark.parametrize("who", NOT_STAFF)
def test_the_summary_refuses_anyone_but_staff(usage_client: UsageClientFactory, who: str) -> None:
    client = usage_client()
    NOT_STAFF[who](client)

    response = _get_usage(client)

    assert response.status_code == 401, response.text
    assert response.json() == NOT_SIGNED_IN


def test_a_refused_summary_request_is_not_counted_as_a_refusal(
    usage_client: UsageClientFactory,
) -> None:
    client = usage_client(message_limit=1, login_limit=1)
    for who in NOT_STAFF.values():
        who(client)
        assert _get_usage(client).status_code == 401
    signed_out(client)

    body = _summary(client)

    for window in ("today", "last_7_days"):
        assert body[window]["refused_rate_limit"] == 0
        assert body[window]["refused_spending_limit"] == 0


def test_the_summary_is_served_in_production_too(usage_client: UsageClientFactory) -> None:
    client = usage_client(production=True)

    refused = _get_usage(client)
    allowed = _get_usage(signed_in_as_staff(client))

    assert refused.status_code == 401
    assert allowed.status_code == 200, allowed.text


def test_the_summary_is_never_cached(usage_client: UsageClientFactory) -> None:
    response = _get_usage(signed_in_as_staff(usage_client()))

    assert response.status_code == 200, response.text
    assert "no-store" in response.headers.get("cache-control", "")


def test_the_summary_is_not_rate_limited(usage_client: UsageClientFactory) -> None:
    client = signed_in_as_staff(usage_client(message_limit=1, login_limit=1))

    statuses = [_get_usage(client).status_code for _ in range(5)]

    assert statuses == [200] * 5
    assert _summary(client)["today"]["refused_rate_limit"] == 0


# Computed at most once every 15 seconds


class Clock:
    """The service's clock, moved forward by the test."""

    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at

    def advance(self, by: timedelta) -> None:
        self.at += by


def test_a_summary_within_fifteen_seconds_is_the_one_already_computed(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    clock = Clock(NOW)
    client = usage_client(clock=clock)
    first = _summary(client)
    _conversation(agent_migrated_engine, EARLIER_TODAY)
    clock.advance(JUST_UNDER_THE_CACHE_WINDOW)

    second = _summary(client)

    assert second == first
    assert second["today"]["conversations_started"] == 0


def test_a_summary_served_from_the_cache_says_when_it_was_computed(
    usage_client: UsageClientFactory,
) -> None:
    clock = Clock(NOW)
    client = usage_client(clock=clock)
    _summary(client)
    clock.advance(JUST_UNDER_THE_CACHE_WINDOW)

    assert _instant(_summary(client)["generated_at"]) == NOW


def test_a_summary_fifteen_seconds_later_is_computed_again(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    clock = Clock(NOW)
    client = usage_client(clock=clock)
    assert _summary(client)["today"]["conversations_started"] == 0
    _conversation(agent_migrated_engine, EARLIER_TODAY)
    clock.advance(CACHE_WINDOW)

    body = _summary(client)

    assert body["today"]["conversations_started"] == 1
    assert _instant(body["generated_at"]) == NOW + CACHE_WINDOW


def _usage_reads(engine: Engine, request: Callable[[], httpx2.Response]) -> int:
    """How many statements on the usage tables run while `request` is answered."""
    statements: list[str] = []

    def record(*args: Any) -> None:
        statements.append(str(args[2]).lower())

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert request().status_code == 200
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return sum(1 for s in statements if any(table in s for table in USAGE_TABLES))


def test_a_cached_summary_reads_no_usage_rows(
    usage_client: UsageClientFactory, agent_app_engine: Engine
) -> None:
    clock = Clock(NOW)
    client = signed_in_as_staff(usage_client(clock=clock))
    computed = _usage_reads(agent_app_engine, lambda: _get_usage(client))
    clock.advance(JUST_UNDER_THE_CACHE_WINDOW)

    cached = _usage_reads(agent_app_engine, lambda: _get_usage(client))

    # Guards the count: if computing it read nothing, a cached answer could not differ.
    assert computed > 0
    assert cached == 0


def test_a_summary_after_the_window_reads_the_usage_rows_again(
    usage_client: UsageClientFactory, agent_app_engine: Engine
) -> None:
    clock = Clock(NOW)
    client = signed_in_as_staff(usage_client(clock=clock))
    assert _get_usage(client).status_code == 200
    clock.advance(CACHE_WINDOW)

    assert _usage_reads(agent_app_engine, lambda: _get_usage(client)) > 0


def test_a_new_app_starts_with_nothing_cached(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    assert _summary(usage_client())["today"]["conversations_started"] == 0
    _conversation(agent_migrated_engine, EARLIER_TODAY)

    body = _summary(usage_client())

    assert body["today"]["conversations_started"] == 1


# The shape and the windows


def test_the_summary_has_the_listed_fields(usage_client: UsageClientFactory) -> None:
    body = _summary(usage_client(limit_usd=1.0))

    assert set(body) == SUMMARY_FIELDS
    assert set(body["today"]) == WINDOW_FIELDS
    assert set(body["last_7_days"]) == WINDOW_FIELDS
    assert set(body["daily_limit"]) == LIMIT_FIELDS


def test_the_windows_start_at_utc_midnight_today_and_six_days_before(
    usage_client: UsageClientFactory,
) -> None:
    body = _summary(usage_client())

    assert _instant(body["generated_at"]) == NOW
    assert _instant(body["today"]["since"]) == TODAY
    assert _instant(body["last_7_days"]["since"]) == WEEK_START


def test_an_empty_database_counts_zero_everywhere(usage_client: UsageClientFactory) -> None:
    body = _summary(usage_client())

    for window in ("today", "last_7_days"):
        assert {field: body[window][field] for field in COUNT_FIELDS} == dict.fromkeys(
            COUNT_FIELDS, 0
        )
        assert body[window]["cost_usd"] == 0


def test_conversations_are_counted_by_when_they_started(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    _conversation(agent_migrated_engine, EARLIER_TODAY)
    _conversation(agent_migrated_engine, EARLIER_TODAY, customer_id=2)
    _conversation(agent_migrated_engine, EARLIER_THIS_WEEK)
    _host(agent_migrated_engine)

    body = _summary(usage_client())

    assert body["today"]["conversations_started"] == 2
    assert body["last_7_days"]["conversations_started"] == 3


def test_only_the_customers_messages_are_counted(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    for _ in range(3):
        _message(agent_migrated_engine, host, EARLIER_TODAY, "user")
    for kind in ("assistant", "tool_call", "tool_result", "reasoning", "other", "handoff"):
        _message(agent_migrated_engine, host, EARLIER_TODAY, kind)
    _message(agent_migrated_engine, host, EARLIER_THIS_WEEK, "user")
    _message(agent_migrated_engine, host, EARLIER_THIS_WEEK, "assistant")

    body = _summary(usage_client())

    assert body["today"]["messages"] == 3
    assert body["last_7_days"]["messages"] == 4


def test_every_model_call_attempt_counts_and_failed_ones_are_errors(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    for _ in range(3):
        _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=10)
    _failed_call(agent_migrated_engine, host, EARLIER_TODAY)
    _failed_call(agent_migrated_engine, host, EARLIER_THIS_WEEK)
    _call(agent_migrated_engine, host, EARLIER_THIS_WEEK, model="free-model", input_tokens=10)

    body = _summary(usage_client())

    assert (body["today"]["model_calls"], body["today"]["model_errors"]) == (4, 1)
    assert (body["last_7_days"]["model_calls"], body["last_7_days"]["model_errors"]) == (6, 2)


def test_tickets_are_counted_by_when_they_were_opened(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _ticket(agent_migrated_engine, host, EARLIER_TODAY)
    _ticket(
        agent_migrated_engine,
        _host(agent_migrated_engine),
        EARLIER_THIS_WEEK,
        closed_at=EARLIER_TODAY,
    )
    _ticket(agent_migrated_engine, _host(agent_migrated_engine), LONG_AGO, closed_at=EARLIER_TODAY)

    body = _summary(usage_client())

    assert body["today"]["tickets_opened"] == 1
    assert body["last_7_days"]["tickets_opened"] == 2


@pytest.mark.parametrize(
    ("at", "in_today", "in_week"),
    [
        (TODAY - ONE_SECOND, 0, 1),
        (TODAY, 1, 1),
        (WEEK_START, 0, 1),
        (WEEK_START - ONE_SECOND, 0, 0),
    ],
    ids=["last_second_of_yesterday", "midnight_today", "midnight_six_days_ago", "just_before"],
)
def test_rows_fall_into_the_windows_by_their_utc_time(
    usage_client: UsageClientFactory,
    agent_migrated_engine: Engine,
    at: datetime,
    in_today: int,
    in_week: int,
) -> None:
    conversation_id = _conversation(agent_migrated_engine, at)
    host = _host(agent_migrated_engine)
    _message(agent_migrated_engine, host, at)
    _failed_call(agent_migrated_engine, host, at)
    _ticket(agent_migrated_engine, conversation_id, at)

    body = _summary(usage_client())

    for window, expected in (("today", in_today), ("last_7_days", in_week)):
        counts = {field: body[window][field] for field in COUNT_FIELDS}
        assert counts == {
            "conversations_started": expected,
            "messages": expected,
            "model_calls": expected,
            "model_errors": expected,
            "tickets_opened": expected,
            "refused_rate_limit": 0,
            "refused_spending_limit": 0,
        }, window


# The cost, priced as the spending guard prices it


def test_each_windows_cost_prices_its_own_calls(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)  # $1.00
    _call(agent_migrated_engine, host, EARLIER_THIS_WEEK, output_tokens=MILLION // 4)  # $0.50
    _call(agent_migrated_engine, host, LONG_AGO, input_tokens=50 * MILLION)  # outside both

    body = _summary(usage_client())

    assert body["today"]["cost_usd"] == pytest.approx(1.0)
    assert body["last_7_days"]["cost_usd"] == pytest.approx(1.5)


def test_failed_calls_are_counted_but_cost_nothing(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _failed_call(agent_migrated_engine, host, EARLIER_TODAY)

    body = _summary(usage_client())

    assert body["today"]["model_calls"] == 1
    assert body["today"]["cost_usd"] == 0


def test_todays_cost_is_exactly_the_spending_guards(
    usage_client: UsageClientFactory,
    agent_migrated_engine: Engine,
    agent_sessions: sessionmaker[Session],
) -> None:
    host = _host(agent_migrated_engine)
    _call(
        agent_migrated_engine,
        host,
        EARLIER_TODAY,
        input_tokens=1_234_567,
        cached_input_tokens=234_567,
        output_tokens=89_013,
    )
    _call(agent_migrated_engine, host, TODAY, model="free-model", input_tokens=777)
    _call(agent_migrated_engine, host, TODAY - ONE_SECOND, input_tokens=MILLION)

    body = _summary(usage_client(limit_usd=5.0))

    guard_cost = _guard_cost_today(agent_sessions, _prices())
    assert guard_cost > 0
    assert body["today"]["cost_usd"] == guard_cost
    assert body["daily_limit"]["used_usd"] == guard_cost


def test_todays_cost_uses_the_guards_price_table(
    usage_client: UsageClientFactory,
    agent_migrated_engine: Engine,
    agent_sessions: sessionmaker[Session],
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)

    client = usage_client(limit_usd=5.0, guard_prices=_prices(1.0), service_prices=_prices(3.0))
    body = _summary(client)

    assert body["today"]["cost_usd"] == _guard_cost_today(agent_sessions, _prices(1.0))
    assert body["daily_limit"]["used_usd"] == body["today"]["cost_usd"]


def test_without_a_limit_there_is_no_daily_limit_but_the_cost_is_still_priced(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)

    body = _summary(usage_client(limit_usd=None))

    assert body["daily_limit"] is None
    assert body["today"]["cost_usd"] == pytest.approx(1.0)


# The daily limit


def test_the_daily_limit_shows_the_limit_and_how_much_of_it_is_used(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)  # $1.00

    body = _summary(usage_client(limit_usd=2.0))

    limit = body["daily_limit"]
    assert limit["limit_usd"] == pytest.approx(2.0)
    assert limit["used_usd"] == pytest.approx(1.0)
    assert limit["used_fraction"] == pytest.approx(0.5)
    assert limit["paused"] is False


def test_a_day_exactly_at_the_limit_is_not_paused(
    usage_client: UsageClientFactory,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    _call(agent_migrated_engine, _host(agent_migrated_engine), EARLIER_TODAY, input_tokens=MILLION)
    client = usage_client(limit_usd=1.0)
    scripted_model.extend([text_reply("It shipped yesterday.")])

    sent = _send(client, _start(client))
    body = _summary(client)

    assert sent.status_code == 200, sent.text
    assert body["daily_limit"]["paused"] is False
    assert body["daily_limit"]["used_fraction"] == pytest.approx(1.0)


def test_a_day_over_the_limit_is_paused_and_messages_are_refused(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    _call(agent_migrated_engine, _host(agent_migrated_engine), EARLIER_TODAY, input_tokens=MILLION)
    client = usage_client(limit_usd=0.999999)

    sent = _send(client, _start(client))
    body = _summary(client)

    assert sent.status_code == 503
    assert sent.json()["code"] == "demo_paused"
    assert body["daily_limit"]["paused"] is True
    assert body["daily_limit"]["used_usd"] == pytest.approx(1.0)


def test_a_model_without_a_price_today_makes_the_cost_unknown_and_pauses(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)
    _call(agent_migrated_engine, host, EARLIER_TODAY, model="mystery-model", input_tokens=10)
    client = usage_client(limit_usd=100.0)

    sent = _send(client, _start(client))
    body = _summary(client)

    assert sent.status_code == 503
    assert body["today"]["cost_usd"] is None
    assert body["last_7_days"]["cost_usd"] is None
    assert body["daily_limit"]["used_usd"] is None
    assert body["daily_limit"]["used_fraction"] is None
    assert body["daily_limit"]["paused"] is True


def test_a_model_without_a_price_earlier_in_the_week_leaves_today_priced(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    host = _host(agent_migrated_engine)
    _call(agent_migrated_engine, host, EARLIER_TODAY, input_tokens=MILLION)
    _call(agent_migrated_engine, host, EARLIER_THIS_WEEK, model="mystery-model", input_tokens=10)

    body = _summary(usage_client(limit_usd=2.0))

    assert body["today"]["cost_usd"] == pytest.approx(1.0)
    assert body["last_7_days"]["cost_usd"] is None
    assert body["daily_limit"]["paused"] is False


def test_a_failed_call_to_a_model_without_a_price_costs_nothing(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    _failed_call(
        agent_migrated_engine, _host(agent_migrated_engine), EARLIER_TODAY, "mystery-model"
    )

    body = _summary(usage_client(limit_usd=1.0))

    assert body["today"]["cost_usd"] == 0
    assert body["daily_limit"]["paused"] is False


# Refusal counters


def test_rate_limit_refusals_are_counted(
    usage_client: UsageClientFactory, scripted_model: ScriptedModel
) -> None:
    client = usage_client(message_limit=1, login_limit=1)
    conversation_id = _start(client)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    assert _send(client, conversation_id).status_code == 200
    assert _send(client, conversation_id).status_code == 429
    wrong = {"email": "ada@example.com", "password": "not-adas-password"}
    assert client.post("/auth/login", json=wrong).status_code == 401
    assert client.post("/auth/login", json=wrong).status_code == 429

    body = _summary(client)

    for window in ("today", "last_7_days"):
        assert body[window]["refused_rate_limit"] == 2
        assert body[window]["refused_spending_limit"] == 0


def test_a_refused_conversation_start_is_counted_as_a_rate_limit_refusal(
    usage_client: UsageClientFactory,
) -> None:
    client = usage_client(message_limit=1)
    _start(client)
    assert client.post("/conversations", json={}).status_code == 429

    assert _summary(client)["today"]["refused_rate_limit"] == 1


def test_spending_refusals_are_counted(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    _call(
        agent_migrated_engine, _host(agent_migrated_engine), EARLIER_TODAY, input_tokens=2 * MILLION
    )
    client = usage_client(limit_usd=1.0)
    conversation_id = _start(client)

    assert _send(client, conversation_id).status_code == 503
    body = _summary(client)

    for window in ("today", "last_7_days"):
        assert body[window]["refused_spending_limit"] == 1
        assert body[window]["refused_rate_limit"] == 0


def test_ending_a_conversation_while_paused_is_not_a_refusal(
    usage_client: UsageClientFactory, agent_migrated_engine: Engine
) -> None:
    _call(
        agent_migrated_engine, _host(agent_migrated_engine), EARLIER_TODAY, input_tokens=2 * MILLION
    )
    client = usage_client(limit_usd=1.0)
    conversation_id = _start(client)
    assert _send(client, conversation_id).status_code == 503

    ended = client.post(f"/conversations/{conversation_id}/end")

    assert ended.status_code == 200, ended.text
    assert _summary(client)["today"]["refused_spending_limit"] == 1


def test_a_request_refused_for_no_session_is_not_counted(
    usage_client: UsageClientFactory,
) -> None:
    client = usage_client(message_limit=5)

    assert client.post("/conversations", json={}).status_code == 401
    assert client.get("/conversations/1").status_code == 401

    body = _summary(client)
    assert body["today"]["refused_rate_limit"] == 0
    assert body["today"]["refused_spending_limit"] == 0


def test_a_new_app_starts_the_counts_from_zero_and_says_since_when(
    usage_client: UsageClientFactory,
) -> None:
    from agent.usage import REFUSAL_COUNTS_NOTE

    first = usage_client(message_limit=1)
    _start(first)
    assert first.post("/conversations", json={}).status_code == 429
    assert _summary(first)["today"]["refused_rate_limit"] == 1

    body = _summary(usage_client(message_limit=1))

    assert body["today"]["refused_rate_limit"] == 0
    assert body["last_7_days"]["refused_rate_limit"] == 0
    assert _instant(body["refusal_counts_since"]) == NOW
    assert body["refusal_counts_note"] == REFUSAL_COUNTS_NOTE


# Aggregates only


def test_the_summary_holds_no_text_ids_names_or_error_details(
    usage_client: UsageClientFactory,
    agent_migrated_engine: Engine,
    scripted_model: ScriptedModel,
) -> None:
    conversation_id = _conversation(agent_migrated_engine, EARLIER_TODAY, UNLISTED_CUSTOMER_ID)
    _message(agent_migrated_engine, conversation_id, EARLIER_TODAY, content=CANARY)
    _call(
        agent_migrated_engine,
        conversation_id,
        EARLIER_TODAY,
        status="error",
        input_tokens=None,
        cached_input_tokens=None,
        output_tokens=None,
        error_type=LEAKY_ERROR_TYPE,
        request_id=LEAKY_REQUEST_ID,
    )
    _ticket(agent_migrated_engine, conversation_id, EARLIER_TODAY)
    client = usage_client(limit_usd=1.0)
    password = CUSTOMER_PASSWORDS["ada@example.com"]
    assert (
        client.post(
            "/auth/login", json={"email": "ada@example.com", "password": password}
        ).status_code
        == 200
    )
    started = client.post("/conversations", json={})
    scripted_model.extend([text_reply(f"Noted: {CANARY}")])
    _send(client, started.json()["id"], f"Remember {CANARY}")

    response = _get_usage(signed_in_as_staff(client))

    assert response.status_code == 200, response.text
    for secret in (
        CANARY,
        str(UNLISTED_CUSTOMER_ID),
        LEAKY_ERROR_TYPE,
        LEAKY_REQUEST_ID,
        "ada@example.com",
        "Ada Lovelace",
        password,
        STAFF_NAME,
    ):
        assert secret not in response.text
