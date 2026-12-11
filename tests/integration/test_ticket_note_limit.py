"""Ticket notes are capped at 20 per ticket (feature 05, review fix A5).

Each repeated escalation in a conversation adds a note to its open ticket, so a customer who
keeps asking could otherwise grow one ticket without bound. Past 20 notes the store answers
409 `note_limit` and changes nothing; the agent treats that answer as "noted", since the
ticket is already open and a person already has the case.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from tests.integration.factories import (
    FixtureBuilder,
    HttpResponse,
    assert_error,
    count_rows,
    load,
)

NOTE_LIMIT = 20
FULL_TICKET = 1
OTHER_TICKET = 2
CLOSED_TICKET = 3


@pytest.fixture
def fixture(client: TestClient) -> dict[str, Any]:
    data = (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1)
        .ticket(FULL_TICKET, 1, order_id=1001, created_days_ago=6)
        .ticket(OTHER_TICKET, 1, created_days_ago=5)
        .ticket(CLOSED_TICKET, 1, status="closed", created_days_ago=5)
        .build()
    )
    load(client, data)
    return data


def add_note(client: TestClient, ticket_id: int, number: int) -> HttpResponse:
    body = {"body": f"Escalated again (model_requested): unresolved #{number}"}
    response: HttpResponse = client.post(f"/tickets/{ticket_id}/notes", json=body)
    return response


def fill(client: TestClient, ticket_id: int, count: int = NOTE_LIMIT) -> None:
    for number in range(count):
        response = add_note(client, ticket_id, number)
        assert response.status_code == 201, response.text


@pytest.mark.usefixtures("fixture")
def test_a_ticket_accepts_its_twentieth_note(client: TestClient) -> None:
    fill(client, FULL_TICKET, NOTE_LIMIT - 1)

    response = add_note(client, FULL_TICKET, NOTE_LIMIT)

    assert response.status_code == 201, response.text
    assert len(client.get(f"/tickets/{FULL_TICKET}").json()["notes"]) == NOTE_LIMIT


@pytest.mark.usefixtures("fixture")
def test_the_twenty_first_note_is_rejected_with_note_limit(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = add_note(client, FULL_TICKET, NOTE_LIMIT + 1)

    assert_error(response, 409, "note_limit")


@pytest.mark.usefixtures("fixture")
def test_a_rejected_note_changes_nothing(client: TestClient, migrated_engine: Engine) -> None:
    fill(client, FULL_TICKET)
    before = client.get(f"/tickets/{FULL_TICKET}").json()

    add_note(client, FULL_TICKET, NOTE_LIMIT + 1)

    assert client.get(f"/tickets/{FULL_TICKET}").json() == before
    assert count_rows(migrated_engine, "ticket_notes") == NOTE_LIMIT


@pytest.mark.usefixtures("fixture")
def test_the_limit_holds_on_every_later_attempt(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    responses = [add_note(client, FULL_TICKET, NOTE_LIMIT + n) for n in range(3)]

    for response in responses:
        assert_error(response, 409, "note_limit")


@pytest.mark.usefixtures("fixture")
def test_the_limit_is_per_ticket(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    response = add_note(client, OTHER_TICKET, 1)

    assert response.status_code == 201, response.text


@pytest.mark.usefixtures("fixture")
def test_the_note_limit_message_names_no_note_text(client: TestClient) -> None:
    fill(client, FULL_TICKET)

    message = assert_error(add_note(client, FULL_TICKET, NOTE_LIMIT + 1), 409, "note_limit")

    assert "unresolved" not in message


@pytest.mark.usefixtures("fixture")
def test_a_closed_ticket_still_answers_ticket_closed_before_any_limit(
    client: TestClient,
) -> None:
    response = add_note(client, CLOSED_TICKET, 1)

    assert_error(response, 409, "ticket_closed")
