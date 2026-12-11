"""Every model call writes a model_calls row with tokens and latency (AC7)."""

from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from tests.agent_fakes import (
    CALL_LATENCY_MS,
    FAKE_MODEL,
    FakeStore,
    ScriptedModel,
    text_reply,
    tool_request,
    transient,
)
from tests.integration.agent.conftest import AgentClientFactory

COLUMNS = (
    "conversation_id",
    "model",
    "attempt",
    "status",
    "error_type",
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "latency_ms",
    "tools_requested",
    "request_id",
)


def _start(client: TestClient, customer_id: int = 1) -> int:
    response = client.post("/conversations", json={"customer_id": customer_id})
    assert response.status_code == 201, response.text
    conversation_id: int = response.json()["id"]
    return conversation_id


def _send(client: TestClient, conversation_id: int, content: str) -> None:
    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": content},
    )
    assert response.status_code == 200, response.text


def _rows(engine: Engine, conversation_id: int | None = None) -> list[dict[str, Any]]:
    query = f"SELECT {', '.join(COLUMNS)} FROM model_calls"
    params: dict[str, Any] = {}
    if conversation_id is not None:
        query += " WHERE conversation_id = :id"
        params["id"] = conversation_id
    with engine.connect() as connection:
        result = connection.execute(text(query + " ORDER BY id"), params)
        return [dict(row._mapping) for row in result]


def test_one_turn_writes_one_row_per_model_call_with_exact_tokens_and_latency(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    scripted_model.extend(
        [
            tool_request(
                ("list_orders", {}),
                input_tokens=1200,
                output_tokens=45,
                cached_input_tokens=1024,
                request_id="req_first",
            ),
            text_reply(
                "You have two orders.",
                input_tokens=1350,
                output_tokens=80,
                cached_input_tokens=None,
                request_id="req_second",
            ),
        ]
    )
    conversation_id = _start(agent_client)

    _send(agent_client, conversation_id, "What have I ordered?")

    assert _rows(agent_migrated_engine) == [
        {
            "conversation_id": conversation_id,
            "model": FAKE_MODEL,
            "attempt": 1,
            "status": "ok",
            "error_type": None,
            "input_tokens": 1200,
            "output_tokens": 45,
            "cached_input_tokens": 1024,
            "latency_ms": CALL_LATENCY_MS,
            "tools_requested": ["list_orders"],
            "request_id": "req_first",
        },
        {
            "conversation_id": conversation_id,
            "model": FAKE_MODEL,
            "attempt": 1,
            "status": "ok",
            "error_type": None,
            "input_tokens": 1350,
            "output_tokens": 80,
            "cached_input_tokens": None,
            "latency_ms": CALL_LATENCY_MS,
            "tools_requested": [],
            "request_id": "req_second",
        },
    ]


def test_three_failures_write_three_error_rows(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    scripted_model.extend([transient(), transient(), transient()])
    conversation_id = _start(agent_client)

    _send(agent_client, conversation_id, "Where is my order?")

    rows = _rows(agent_migrated_engine)
    assert [r["attempt"] for r in rows] == [1, 2, 3]
    assert all(r["status"] == "error" for r in rows)
    assert all(r["error_type"] == "RateLimitError" for r in rows)
    assert all(r["input_tokens"] is None and r["output_tokens"] is None for r in rows)
    assert all(r["cached_input_tokens"] is None for r in rows)
    assert all(r["latency_ms"] == CALL_LATENCY_MS for r in rows)
    assert all(r["tools_requested"] == [] for r in rows)
    assert all(r["conversation_id"] == conversation_id for r in rows)


def test_retried_call_that_succeeds_writes_every_attempt(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    scripted_model.extend([transient(), transient(), text_reply("Here you go.")])
    conversation_id = _start(agent_client)

    _send(agent_client, conversation_id, "Orders?")

    rows = _rows(agent_migrated_engine)
    assert [(r["attempt"], r["status"]) for r in rows] == [(1, "error"), (2, "error"), (3, "ok")]


def test_tool_limit_turn_writes_eleven_rows(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    scripted_model.extend(tool_request(("list_orders", {})) for _ in range(11))
    conversation_id = _start(agent_client)

    _send(agent_client, conversation_id, "Keep going.")

    assert len(_rows(agent_migrated_engine, conversation_id)) == 11


def test_rows_belong_to_the_conversation_that_made_the_call(
    agent_client: TestClient, scripted_model: ScriptedModel, agent_migrated_engine: Engine
) -> None:
    scripted_model.extend([text_reply("One."), text_reply("Two."), text_reply("Three.")])
    first = _start(agent_client, 1)
    second = _start(agent_client, 2)

    _send(agent_client, first, "a")
    _send(agent_client, second, "b")
    _send(agent_client, second, "c")

    assert len(_rows(agent_migrated_engine, first)) == 1
    assert len(_rows(agent_migrated_engine, second)) == 2


def test_unexpected_model_error_still_writes_an_error_row(
    agent_client_factory: AgentClientFactory,
    fake_store: FakeStore,
    scripted_model: ScriptedModel,
    agent_migrated_engine: Engine,
) -> None:
    client = agent_client_factory(fake_store.transport, raise_server_exceptions=False)
    scripted_model.extend([RuntimeError("disk full on 10.0.0.5")])
    conversation_id = _start(client)

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        params={"stream": "false"},
        json={"content": "Where is my order?"},
    )

    assert response.status_code == 500
    rows = _rows(agent_migrated_engine, conversation_id)
    assert [(r["attempt"], r["status"], r["error_type"]) for r in rows] == [
        (1, "error", "RuntimeError")
    ]
    assert rows[0]["input_tokens"] is None
    assert rows[0]["latency_ms"] == CALL_LATENCY_MS
