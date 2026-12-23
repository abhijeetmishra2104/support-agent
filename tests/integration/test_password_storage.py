"""Passwords are stored only as Argon2id hashes (feature 12, AC1).

Every path that writes accounts is checked: `POST /admin/reset`, the seed command's
loader, and `POST /admin/load`. Each stores an Argon2id hash for a password, NULL for a
customer without one, and the plain password nowhere in the store's database. The database
itself refuses anything but an Argon2id hash, and no read route returns a hash.
"""

from datetime import datetime
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.seed.generate import build_seed_fixture
from backend.services.fixtures import load_fixture
from tests.integration.factories import STORE_TABLES, FixtureBuilder, assert_error, load

ARGON2ID_PREFIX = "$argon2id$"
DEMO_CUSTOMER_IDS = (1, 2, 3, 4)
DEMO_CUSTOMER_PASSWORD = "demo-customer-pass"  # gitleaks:allow
DEMO_STAFF_EMAIL = "staff@example.com"
DEMO_STAFF_PASSWORD = "demo-staff-pass"  # gitleaks:allow
CUSTOMER_PASSWORD = "fixture-customer-4471"
STAFF_PASSWORD = "fixture-staff-9062"  # gitleaks:allow
NOW = "2025-01-15T09:30:00Z"


def _customer_hashes(engine: Engine) -> dict[int, str | None]:
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT id, password_hash FROM customers ORDER BY id"))
        return {customer_id: password_hash for customer_id, password_hash in rows}


def _staff_rows(engine: Engine) -> list[dict[str, Any]]:
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT * FROM staff ORDER BY id")).mappings()
        return [dict(row) for row in rows]


def _all_stored_text(engine: Engine) -> str:
    """Every value in every store table, as one string to search for a plain password."""
    parts: list[str] = []
    with engine.connect() as connection:
        for table in STORE_TABLES:
            for row in connection.execute(text(f"SELECT * FROM {table}")).mappings():
                parts.extend(str(value) for value in row.values())
    return "\n".join(parts)


def _assert_argon2id_of(password_hash: str | None, password: str) -> None:
    assert password_hash is not None
    assert password_hash.startswith(ARGON2ID_PREFIX), password_hash[:12]
    assert PasswordHasher().verify(password_hash, password) is True


def _fixture_with_accounts() -> dict[str, Any]:
    return (
        FixtureBuilder()
        .customer(1, email="ada@example.com", password=CUSTOMER_PASSWORD)
        .customer(2, email="ben@example.com")
        .staff(1, email="desk@example.com", name="Desk", password=STAFF_PASSWORD)
        .build()
    )


# POST /admin/reset


def test_reset_stores_argon2id_hashes_for_the_demo_customers(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert client.post("/admin/reset").status_code == 200

    hashes = _customer_hashes(migrated_engine)

    for customer_id in DEMO_CUSTOMER_IDS:
        _assert_argon2id_of(hashes[customer_id], DEMO_CUSTOMER_PASSWORD)


def test_reset_leaves_the_other_customers_without_a_password(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert client.post("/admin/reset").status_code == 200

    hashes = _customer_hashes(migrated_engine)

    assert len(hashes) == 50
    assert [i for i, h in hashes.items() if i not in DEMO_CUSTOMER_IDS and h is not None] == []


def test_reset_stores_the_demo_staff_member_with_an_argon2id_hash(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert client.post("/admin/reset").status_code == 200

    staff = _staff_rows(migrated_engine)

    assert [(s["email"], s["role"]) for s in staff] == [(DEMO_STAFF_EMAIL, "staff")]
    _assert_argon2id_of(staff[0]["password_hash"], DEMO_STAFF_PASSWORD)


def test_reset_stores_no_plain_password_anywhere(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert client.post("/admin/reset").status_code == 200

    stored = _all_stored_text(migrated_engine)

    assert DEMO_CUSTOMER_PASSWORD not in stored
    assert DEMO_STAFF_PASSWORD not in stored


def test_the_demo_customers_get_different_hashes_for_the_same_password(
    client: TestClient, migrated_engine: Engine
) -> None:
    assert client.post("/admin/reset").status_code == 200

    hashes = _customer_hashes(migrated_engine)

    assert len({hashes[i] for i in DEMO_CUSTOMER_IDS}) == len(DEMO_CUSTOMER_IDS)


def test_reset_counts_the_staff_member(client: TestClient) -> None:
    response = client.post("/admin/reset")

    assert response.status_code == 200
    assert response.json()["staff"] == 1


# The seed command's path: build_seed_fixture through load_fixture


def test_the_seed_command_path_stores_only_argon2id_hashes(
    session_factory: sessionmaker[Session], migrated_engine: Engine, fixed_now: datetime
) -> None:
    with session_factory() as session:
        load_fixture(session, build_seed_fixture(fixed_now))
        session.commit()

    hashes = _customer_hashes(migrated_engine)
    staff = _staff_rows(migrated_engine)
    for customer_id in DEMO_CUSTOMER_IDS:
        _assert_argon2id_of(hashes[customer_id], DEMO_CUSTOMER_PASSWORD)
    _assert_argon2id_of(staff[0]["password_hash"], DEMO_STAFF_PASSWORD)
    stored = _all_stored_text(migrated_engine)
    assert DEMO_CUSTOMER_PASSWORD not in stored
    assert DEMO_STAFF_PASSWORD not in stored


# POST /admin/load


def test_load_stores_an_argon2id_hash_for_a_customer_password(
    client: TestClient, migrated_engine: Engine
) -> None:
    load(client, _fixture_with_accounts())

    _assert_argon2id_of(_customer_hashes(migrated_engine)[1], CUSTOMER_PASSWORD)


def test_load_stores_null_for_a_customer_without_a_password(
    client: TestClient, migrated_engine: Engine
) -> None:
    load(client, _fixture_with_accounts())

    assert _customer_hashes(migrated_engine)[2] is None


def test_load_stores_an_argon2id_hash_for_a_staff_password(
    client: TestClient, migrated_engine: Engine
) -> None:
    load(client, _fixture_with_accounts())

    staff = _staff_rows(migrated_engine)

    assert [(s["id"], s["email"], s["name"], s["role"]) for s in staff] == [
        (1, "desk@example.com", "Desk", "staff")
    ]
    _assert_argon2id_of(staff[0]["password_hash"], STAFF_PASSWORD)


def test_load_stores_no_plain_password_anywhere(
    client: TestClient, migrated_engine: Engine
) -> None:
    load(client, _fixture_with_accounts())

    stored = _all_stored_text(migrated_engine)

    assert CUSTOMER_PASSWORD not in stored
    assert STAFF_PASSWORD not in stored


def test_load_counts_staff_rows(client: TestClient) -> None:
    counts = load(client, _fixture_with_accounts())

    assert counts["staff"] == 1
    assert counts["customers"] == 2


def test_load_replaces_earlier_staff(client: TestClient, migrated_engine: Engine) -> None:
    load(client, _fixture_with_accounts())

    load(client, FixtureBuilder().customer(1).build())

    assert _staff_rows(migrated_engine) == []


def test_load_response_never_echoes_a_password(client: TestClient) -> None:
    response = client.post("/admin/load", json=_fixture_with_accounts())

    assert response.status_code == 200
    assert CUSTOMER_PASSWORD not in response.text
    assert STAFF_PASSWORD not in response.text


@pytest.mark.parametrize(
    "password",
    ["x3318ab", "leak-marker-3318-".ljust(129, "p")],
    ids=["too-short", "too-long"],
)
def test_a_rejected_password_is_not_echoed_and_nothing_is_written(
    client: TestClient, migrated_engine: Engine, password: str
) -> None:
    load(client, _fixture_with_accounts())
    data = FixtureBuilder().customer(5, password=password).build()

    response = client.post("/admin/load", json=data)

    assert_error(response, 422, "invalid_input")
    assert "3318" not in response.text
    assert _customer_hashes(migrated_engine).keys() == {1, 2}


def test_a_staff_member_without_a_password_is_refused_by_the_loader(
    client: TestClient,
) -> None:
    data = FixtureBuilder().staff(1, password=STAFF_PASSWORD).build()
    del data["staff"][0]["password"]

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")


def test_a_ready_made_hash_cannot_be_loaded(client: TestClient, migrated_engine: Engine) -> None:
    data = FixtureBuilder().customer(1).build()
    data["customers"][0]["password_hash"] = "plain-text-pretending-to-be-a-hash"

    assert_error(client.post("/admin/load", json=data), 422, "invalid_input")
    assert _customer_hashes(migrated_engine) == {}


# Reads never return a hash or a password


@pytest.mark.parametrize("path", ["/customers", "/customers/1"])
def test_customer_reads_never_return_a_hash(client: TestClient, path: str) -> None:
    load(client, _fixture_with_accounts())

    response = client.get(path)

    assert response.status_code == 200
    assert "password" not in response.text
    assert ARGON2ID_PREFIX not in response.text


def test_customer_read_has_exactly_the_documented_fields(client: TestClient) -> None:
    load(client, _fixture_with_accounts())

    body = client.get("/customers/1").json()

    assert set(body) == {"id", "name", "email", "created_at", "addresses"}


# The database refuses anything but an Argon2id hash


def _insert_customer(connection: Any, password_hash: str | None) -> None:
    connection.execute(
        text(
            "INSERT INTO customers (id, name, email, created_at, password_hash) "
            "VALUES (1, 'Ada', 'ada@example.com', :now, :hash)"
        ),
        {"now": NOW, "hash": password_hash},
    )


def _insert_staff(connection: Any, password_hash: str | None, role: str = "staff") -> None:
    connection.execute(
        text(
            "INSERT INTO staff (id, name, email, password_hash, role, created_at) "
            "VALUES (1, 'Desk', 'desk@example.com', :hash, :role, :now)"
        ),
        {"now": NOW, "hash": password_hash, "role": role},
    )


@pytest.mark.parametrize(
    "password_hash",
    [CUSTOMER_PASSWORD, "$argon2i$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA", "$2b$12$abcdefghij", ""],
    ids=["plain", "argon2i", "bcrypt", "empty"],
)
def test_the_database_refuses_a_customer_hash_that_is_not_argon2id(
    migrated_engine: Engine, password_hash: str
) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_customer(connection, password_hash)


def test_the_database_accepts_a_customer_without_a_hash(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer(connection, None)

    assert _customer_hashes(migrated_engine) == {1: None}


def test_the_database_accepts_an_argon2id_customer_hash(migrated_engine: Engine) -> None:
    password_hash = PasswordHasher().hash(CUSTOMER_PASSWORD)
    with migrated_engine.begin() as connection:
        _insert_customer(connection, password_hash)

    assert _customer_hashes(migrated_engine) == {1: password_hash}


@pytest.mark.parametrize(
    "password_hash", [STAFF_PASSWORD, "$argon2i$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA", None]
)
def test_the_database_refuses_a_staff_row_without_an_argon2id_hash(
    migrated_engine: Engine, password_hash: str | None
) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_staff(connection, password_hash)


@pytest.mark.parametrize("role", ["admin", "customer", ""])
def test_the_database_refuses_a_staff_role_other_than_staff(
    migrated_engine: Engine, role: str
) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_staff(connection, PasswordHasher().hash(STAFF_PASSWORD), role=role)


def test_the_database_refuses_a_repeated_staff_email(migrated_engine: Engine) -> None:
    password_hash = PasswordHasher().hash(STAFF_PASSWORD)
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_staff(connection, password_hash)
        connection.execute(
            text(
                "INSERT INTO staff (id, name, email, password_hash, role, created_at) "
                "VALUES (2, 'Other', 'desk@example.com', :hash, 'staff', :now)"
            ),
            {"now": NOW, "hash": password_hash},
        )


# Migration 0003


def test_customers_have_a_nullable_password_hash_column(migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns("customers")}

    assert columns["password_hash"]["nullable"] is True


def test_the_staff_table_has_the_planned_columns(migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns("staff")}

    assert set(columns) == {"id", "name", "email", "password_hash", "role", "created_at"}
    assert columns["password_hash"]["nullable"] is False


def test_downgrading_0003_removes_accounts_and_keeps_customers(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer(connection, PasswordHasher().hash(CUSTOMER_PASSWORD))
    try:
        command.downgrade(alembic_config, "0002")
        assert "staff" not in inspect(migrated_engine).get_table_names()
        columns = {c["name"] for c in inspect(migrated_engine).get_columns("customers")}
        assert "password_hash" not in columns
        with migrated_engine.connect() as connection:
            remaining = connection.execute(text("SELECT id FROM customers")).scalars().all()
        assert remaining == [1]
    finally:
        # Later tests share this database, so the schema must be back whatever happened.
        command.upgrade(alembic_config, "head")

    # Upgrading again leaves existing customers without a password: they cannot sign in.
    assert _customer_hashes(migrated_engine) == {1: None}
