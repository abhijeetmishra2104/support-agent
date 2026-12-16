"""The daily spending guard on the message route (feature 08, AC "passing the daily cost
limit returns the paused message").

When the day's recorded model cost is strictly above DAILY_COST_LIMIT_USD, a new message is
answered with 503 `demo_paused`, the paused message and a Retry-After of the seconds left
until the next UTC midnight. It is refused before anything happens: no model call, no store
call, no message or model-call row. The reply is JSON even when a stream was asked for. A
missing conversation is still 404 and an ended one still 409, as before.

The service is the real one over the test database, with a scripted model, a fake store,
its own price table and a fixed clock. Cost rows are written straight into `model_calls`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.config import AgentSettings
from tests.agent_fakes import (
    FAKE_EMBEDDING_MODEL,
    FAKE_MODEL,
    FakeStore,
    HashingEmbedder,
    RecordingSleep,
    ScriptedModel,
    text_reply,
)
from tests.integration.agent.conftest import AGENT_BASE_URL, build_agent_service

if TYPE_CHECKING:
    from agent.spending import Price

NOW = datetime(2026, 12, 11, 20, 0, 0, tzinfo=UTC)
SECONDS_TO_MIDNIGHT = 4 * 60 * 60
EARLIER_TODAY = datetime(2026, 12, 11, 10, 0, 0, tzinfo=UTC)
NEXT_DAY = datetime(2026, 12, 12, 0, 0, 5, tzinfo=UTC)
MILLION = 1_000_000
LIMIT_USD = 1.0
NOT_STREAMED = {"stream": "false"}
STREAMED = {"stream": "true"}
WEB_ORIGIN = "http://localhost:5173"
ACAO = "access-control-allow-origin"


def _paused_message() -> str:
    from agent.spending import PAUSED_MESSAGE

    return PAUSED_MESSAGE


def _prices(fake_model_input_per_million: float = 0) -> dict[str, Price]:
    from agent.spending import Price

    return {
        "paid-model": Price(input=1.0, cached_input=0.5, output=2.0),
        "free-model": Price(input=0, cached_input=0, output=0),
        # The scripted model and the hashing embedder record calls too; free unless a test
        # prices them.
        FAKE_MODEL: Price(input=fake_model_input_per_million, cached_input=0, output=0),
        FAKE_EMBEDDING_MODEL: Price(input=0, cached_input=0, output=0),
    }


class GuardedClientFactory(Protocol):
    def __call__(
        self,
        *,
        limit_usd: float | None = LIMIT_USD,
        now: datetime = NOW,
        prices: Mapping[str, Price] | None = None,
        web_origin: str | None = None,
    ) -> TestClient: ...


@pytest.fixture
def guarded_client(
    agent_settings: AgentSettings,
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    model_sleep: RecordingSleep,
    hashing_embedder: HashingEmbedder,
) -> Iterator[GuardedClientFactory]:
    """An agent API whose service has a spending guard (or none) and a fixed clock."""
    from agent.api import create_app
    from agent.spending import SpendingGuard

    with ExitStack() as stack:

        def build(
            *,
            limit_usd: float | None = LIMIT_USD,
            now: datetime = NOW,
            prices: Mapping[str, Price] | None = None,
            web_origin: str | None = None,
        ) -> TestClient:
            service = build_agent_service(
                agent_sessions, scripted_model, fake_store.transport, model_sleep, hashing_embedder
            )
            guard = (
                None
                if limit_usd is None
                else SpendingGuard(
                    limit_usd=limit_usd, prices=prices if prices is not None else _prices()
                )
            )
            service = dataclasses.replace(service, spending=guard, now=lambda: now)
            settings = dataclasses.replace(agent_settings, web_origin=web_origin)
            client = TestClient(create_app(settings, service=service), base_url=AGENT_BASE_URL)
            return stack.enter_context(client)

        yield build


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = client.post("/conversations", json={"customer_id": customer_id})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _send(
    client: TestClient,
    conversation_id: int,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    return client.post(
        f"/conversations/{conversation_id}/messages",
        params=params if params is not None else NOT_STREAMED,
        json={"content": "Where is my order?"},
        headers=headers,
    )


def _spend(
    engine: Engine,
    model: str = "paid-model",
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    at: datetime = EARLIER_TODAY,
) -> None:
    """Record a model call of the day under a conversation of its own."""
    with engine.begin() as connection:
        conversation_id = connection.execute(
            text("INSERT INTO conversations (customer_id) VALUES (2) RETURNING id")
        ).scalar_one()
        connection.execute(
            text(
                "INSERT INTO model_calls (conversation_id, model, attempt, status, input_tokens, "
                "output_tokens, cached_input_tokens, latency_ms, purpose, created_at) VALUES "
                "(:conversation_id, :model, 1, 'ok', :input_tokens, :output_tokens, 0, 100, "
                "'turn', :created_at)"
            ),
            {
                "conversation_id": conversation_id,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "created_at": at,
            },
        )


def _count(engine: Engine, table: str) -> int:
    with engine.connect() as connection:
        # Table names are constants in this file, never input.
        count: int = connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
    return count


def _assert_paused(response: httpx2.Response, retry_after: int = SECONDS_TO_MIDNIGHT) -> None:
    assert response.status_code == 503, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"code": "demo_paused", "message": _paused_message()}
    assert response.headers["retry-after"] == str(retry_after)


# Under or at the limit: nothing changes


def test_without_a_limit_a_costly_day_is_not_paused(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = guarded_client(limit_usd=None)
    _spend(agent_migrated_engine, input_tokens=500 * MILLION)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    conversation_id = _start(client)

    response = _send(client, conversation_id)

    assert response.status_code == 200, response.text
    assert response.json()["reply"] == "It shipped yesterday."


def test_a_day_exactly_at_the_limit_is_not_paused(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=MILLION)  # exactly $1.00
    scripted_model.extend([text_reply("It shipped yesterday.")])
    conversation_id = _start(client)

    response = _send(client, conversation_id)

    assert response.status_code == 200, response.text
    assert response.json()["reply"] == "It shipped yesterday."


# Over the limit: paused, and nothing happens


@pytest.mark.parametrize(
    "params", [NOT_STREAMED, STREAMED, None], ids=["whole", "stream", "default"]
)
def test_a_day_over_the_limit_answers_503_with_the_paused_message(
    guarded_client: GuardedClientFactory,
    agent_migrated_engine: Engine,
    params: dict[str, str] | None,
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=MILLION + 1)
    conversation_id = _start(client)

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params=params,
        json={"content": "Where is my order?"},
    )

    _assert_paused(response)


@pytest.mark.parametrize("params", [NOT_STREAMED, STREAMED], ids=["whole", "stream"])
def test_a_paused_message_calls_no_model_and_no_store_and_saves_nothing(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    agent_migrated_engine: Engine,
    params: dict[str, str],
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)
    # Scripted so that a turn which slipped past the guard would succeed rather than fail.
    scripted_model.extend([text_reply("It shipped yesterday.")])
    conversation_id = _start(client)
    store_requests = list(fake_store.requests)
    messages = _count(agent_migrated_engine, "messages")
    model_calls = _count(agent_migrated_engine, "model_calls")

    response = _send(client, conversation_id, params)

    _assert_paused(response)
    assert scripted_model.requests == []
    assert fake_store.requests == store_requests
    assert _count(agent_migrated_engine, "messages") == messages
    assert _count(agent_migrated_engine, "model_calls") == model_calls


def test_retry_after_counts_down_to_the_next_utc_midnight(
    guarded_client: GuardedClientFactory, agent_migrated_engine: Engine
) -> None:
    client = guarded_client(now=datetime(2026, 12, 11, 23, 59, 30, tzinfo=UTC))
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)
    conversation_id = _start(client)

    _assert_paused(_send(client, conversation_id), retry_after=30)


def test_the_turn_just_finished_counts_towards_the_next_message(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    # The scripted model reports 100 input tokens per call; at $10,000 per million that is
    # $1.00, over a $0.50 limit once the first turn is recorded.
    client = guarded_client(limit_usd=0.5, prices=_prices(fake_model_input_per_million=10_000))
    scripted_model.extend([text_reply("It shipped yesterday."), text_reply("Never sent.")])
    conversation_id = _start(client)

    first = _send(client, conversation_id)
    second = _send(client, conversation_id)

    assert first.status_code == 200, first.text
    _assert_paused(second)
    assert len(scripted_model.requests) == 1


def test_paused_responses_can_be_read_by_the_web_ui(
    guarded_client: GuardedClientFactory, agent_migrated_engine: Engine
) -> None:
    client = guarded_client(web_origin=WEB_ORIGIN)
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)
    conversation_id = _start(client)

    response = _send(client, conversation_id, headers={"origin": WEB_ORIGIN})

    _assert_paused(response)
    assert response.headers[ACAO] == WEB_ORIGIN


# Ordering against the other refusals


@pytest.mark.parametrize("params", [NOT_STREAMED, STREAMED], ids=["whole", "stream"])
def test_a_missing_conversation_is_still_404_while_paused(
    guarded_client: GuardedClientFactory,
    agent_migrated_engine: Engine,
    params: dict[str, str],
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)

    response = _send(client, 999_999, params)

    assert response.status_code == 404
    assert response.json()["code"] == "conversation_not_found"


def test_an_ended_conversation_is_still_409_while_paused(
    guarded_client: GuardedClientFactory, agent_migrated_engine: Engine
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)
    conversation_id = _start(client)
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE conversations SET ended_at = now(), end_reason = 'requested' WHERE id = :id"
            ),
            {"id": conversation_id},
        )

    response = _send(client, conversation_id)

    assert response.status_code == 409


# The day and the prices


def test_the_next_utc_day_starts_from_zero(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = guarded_client(now=NEXT_DAY)
    _spend(agent_migrated_engine, input_tokens=5 * MILLION, at=EARLIER_TODAY)
    scripted_model.extend([text_reply("It shipped yesterday.")])
    conversation_id = _start(client)

    response = _send(client, conversation_id)

    assert response.status_code == 200, response.text


def test_a_model_without_a_price_in_todays_calls_pauses_the_demo(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = guarded_client(limit_usd=100.0)
    _spend(agent_migrated_engine, "mystery-model", input_tokens=10)
    conversation_id = _start(client)

    _assert_paused(_send(client, conversation_id))
    assert scripted_model.requests == []


def test_a_zero_limit_with_only_free_models_is_never_paused(
    guarded_client: GuardedClientFactory,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = guarded_client(limit_usd=0.0)
    _spend(agent_migrated_engine, "free-model", input_tokens=90 * MILLION, output_tokens=MILLION)
    scripted_model.extend([text_reply("First."), text_reply("Second.")])
    conversation_id = _start(client)

    first = _send(client, conversation_id)
    second = _send(client, conversation_id)

    assert (first.status_code, second.status_code) == (200, 200)


# Other routes are not paused


def test_reading_a_transcript_is_not_paused(
    guarded_client: GuardedClientFactory, agent_migrated_engine: Engine
) -> None:
    client = guarded_client()
    _spend(agent_migrated_engine, input_tokens=2 * MILLION)
    conversation_id = _start(client)

    response = client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200
