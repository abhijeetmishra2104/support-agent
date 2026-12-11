"""A store ticket id is never handed out twice, even across fixture loads (feature 05, smoke
finding S4).

The agent database keeps each store ticket id it has seen, and that id is unique there. A
load that restarted ticket ids at the fixture's highest id + 1 gave a new ticket the id of
one an earlier run had already opened; the agent's insert then failed and the model opened
another ticket. So after `POST /admin/load` or `POST /admin/reset`, a ticket created
through `POST /tickets` gets an id above every ticket id the store has handed out before
and above every ticket id in the fixture. Every other table still restarts
deterministically at the fixture's highest id + 1, so eval and test runs stay repeatable.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from tests.integration.factories import FixtureBuilder, load

TICKET = {"customer_id": 1, "reason": "Test", "summary": "Test"}


def _new_ticket(client: TestClient) -> int:
    response = client.post("/tickets", json=TICKET)
    assert response.status_code == 201, response.text
    ticket_id: int = response.json()["id"]
    return ticket_id


def _new_tickets(client: TestClient, count: int) -> list[int]:
    return [_new_ticket(client) for _ in range(count)]


def _reset(client: TestClient) -> None:
    response = client.post("/admin/reset")
    assert response.status_code == 200, response.text


def _with_tickets(*ticket_ids: int) -> dict[str, Any]:
    builder = FixtureBuilder().customer(1).order(1001, 1)
    for ticket_id in ticket_ids:
        builder.ticket(ticket_id, 1)
    return builder.build()


# After a load


def test_ticket_after_a_load_is_above_every_ticket_created_before_it(
    client: TestClient,
) -> None:
    load(client, _with_tickets(4, 5))
    earlier = _new_tickets(client, 3)

    load(client, _with_tickets(2))
    new = _new_ticket(client)

    assert new > max(earlier), (earlier, new)
    assert new > 2


def test_ticket_after_a_load_without_tickets_is_above_every_earlier_ticket(
    client: TestClient,
) -> None:
    load(client, _with_tickets())
    earlier = _new_tickets(client, 2)

    load(client, _with_tickets())
    new = _new_ticket(client)

    assert new > max(earlier), (earlier, new)


def test_ticket_after_a_load_is_above_every_ticket_id_in_the_fixture(
    client: TestClient,
) -> None:
    load(client, _with_tickets())
    earlier = _new_tickets(client, 2)

    load(client, _with_tickets(40, 7))
    new = _new_ticket(client)

    assert new > 40
    assert new > max(earlier)


def test_ticket_ids_loaded_earlier_are_not_handed_out_after_the_next_load(
    client: TestClient,
) -> None:
    load(client, _with_tickets(30, 31))

    load(client, _with_tickets(1))
    new = _new_ticket(client)

    assert new > 31, new


def test_two_loads_in_a_row_keep_ticket_ids_above_every_earlier_one(client: TestClient) -> None:
    load(client, _with_tickets(4))
    earlier = _new_tickets(client, 3)

    load(client, _with_tickets())
    load(client, _with_tickets(2))
    new = _new_ticket(client)

    assert new > max(earlier), (earlier, new)
    assert new > 4


def test_no_ticket_id_is_ever_handed_out_twice_across_loads(client: TestClient) -> None:
    handed_out: list[int] = []
    for fixture_tickets in [(4, 5), (), (2,), (5,)]:
        load(client, _with_tickets(*fixture_tickets))
        handed_out.extend(_new_tickets(client, 2))

    assert len(set(handed_out)) == len(handed_out), handed_out
    assert handed_out == sorted(handed_out), handed_out


# After a reset


def test_ticket_after_a_reset_is_above_every_ticket_created_before_it(
    client: TestClient,
) -> None:
    _reset(client)
    earlier = _new_tickets(client, 2)

    _reset(client)
    new = _new_ticket(client)

    assert new > max(earlier), (earlier, new)


def test_ticket_after_a_reset_is_above_the_tickets_of_an_earlier_load(
    client: TestClient,
) -> None:
    load(client, _with_tickets(70))

    _reset(client)
    new = _new_ticket(client)

    assert new > 70, new


def test_ticket_after_a_load_is_above_tickets_created_after_a_reset(client: TestClient) -> None:
    _reset(client)
    earlier = _new_tickets(client, 2)

    load(client, _with_tickets())
    new = _new_ticket(client)

    assert new > max(earlier), (earlier, new)


# Every other table still restarts at the fixture's highest id + 1


def _rich() -> dict[str, Any]:
    """Higher ids than `_small` in every table, and a refund, reply and note to add to."""
    data = (
        FixtureBuilder()
        .customer(9)
        .order(1009, 9, total_cents=50000)
        .refund(9, 1009, 100)
        .ticket(9, 9)
        .reply(9, 9, "A reply")
        .note(9, 9, "A note")
        .build()
    )
    data["order_items"][0]["id"] = 9
    return data


def _small() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1)
        .order(1001, 1, total_cents=50000)
        .refund(2, 1001, 100)
        .ticket(3, 1)
        .reply(4, 3, "A reply")
        .note(5, 3, "A note")
        .build()
    )


def _grow_everything(client: TestClient) -> None:
    """Create rows through the routes so every sequence moves past the fixture's ids."""
    refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
    for _ in range(3):
        assert client.post("/orders/1009/refunds", json=refund).status_code == 201
        assert client.post("/tickets/9/replies", json={"body": "Hi"}).status_code == 201
        assert client.post("/tickets/9/notes", json={"body": "Note"}).status_code == 201


def test_refund_after_a_load_gets_the_highest_fixture_id_plus_one(client: TestClient) -> None:
    load(client, _rich())
    _grow_everything(client)

    load(client, _small())
    refund = {"amount_cents": 100, "reason": "Test", "approved_by": "agent"}
    response = client.post("/orders/1001/refunds", json=refund)

    assert response.status_code == 201, response.text
    assert response.json()["id"] == 3


def test_reply_and_note_after_a_load_get_the_highest_fixture_id_plus_one(
    client: TestClient,
) -> None:
    load(client, _rich())
    _grow_everything(client)

    load(client, _small())
    replied = client.post("/tickets/3/replies", json={"body": "Hi"}).json()
    noted = client.post("/tickets/3/notes", json={"body": "Note"}).json()

    assert replied["replies"][-1]["id"] == 5
    assert noted["notes"][-1]["id"] == 6


@pytest.mark.parametrize(
    ("table", "expected"),
    [("customers", 2), ("addresses", 2), ("orders", 1002), ("order_items", 2)],
)
def test_tables_without_a_create_route_restart_at_the_highest_fixture_id_plus_one(
    client: TestClient, migrated_engine: Engine, table: str, expected: int
) -> None:
    # These tables have no create route, so the next id is read from the table's sequence.
    load(client, _rich())

    load(client, _small())
    with migrated_engine.begin() as connection:
        next_id = connection.execute(
            text("SELECT nextval(pg_get_serial_sequence(:table, 'id'))"), {"table": table}
        ).scalar_one()

    assert next_id == expected
