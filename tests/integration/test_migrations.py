"""All schema comes from Alembic migrations in `backend/migrations/` (AC8)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, Connection, Engine, Integer, inspect, text
from sqlalchemy.exc import IntegrityError

import backend.models  # noqa: F401  # importing the package registers every table on Base
from backend.models.base import Base
from tests.integration.factories import STORE_TABLES

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2025, 1, 15, 9, 30, tzinfo=UTC)


def _table_names(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names())


def _insert_customer_and_order(connection: Connection) -> None:
    connection.execute(
        text(
            "INSERT INTO customers (id, name, email, created_at) "
            "VALUES (1, 'Ada', 'ada@example.com', :now)"
        ),
        {"now": NOW},
    )
    connection.execute(
        text(
            "INSERT INTO orders (id, customer_id, status, placed_at, shipping_line1, "
            "shipping_city, shipping_region, shipping_postal_code, shipping_country) "
            "VALUES (1001, 1, 'placed', :now, '1 Main St', 'Springfield', 'IL', '62701', 'US')"
        ),
        {"now": NOW},
    )


def _model_check_constraints(table: str) -> list[CheckConstraint]:
    return [c for c in Base.metadata.tables[table].constraints if isinstance(c, CheckConstraint)]


def _database_check_definitions(connection: Connection, table: str) -> set[str]:
    rows = connection.execute(
        text(
            "SELECT pg_get_constraintdef(oid, true) FROM pg_constraint "
            "WHERE conrelid = CAST(:table AS regclass) AND contype = 'c'"
        ),
        {"table": table},
    )
    return {definition for (definition,) in rows}


def _normalised_model_check_definitions(connection: Connection, table: str) -> set[str]:
    """Let Postgres rewrite each model CHECK the way it stores one, so texts compare exactly.

    Postgres turns `status IN (...)` into `status::text = ANY (ARRAY[...])`, so the model's
    text cannot be compared with the stored text directly. Adding the model's expression
    to an empty copy of the table and reading it back puts both in the same form.
    """
    probe = f"check_probe_{table}"
    # Table names come from Base.metadata, not from input, so interpolation is safe here.
    connection.execute(text(f"CREATE TEMP TABLE {probe} (LIKE {table})"))
    for index, constraint in enumerate(_model_check_constraints(table)):
        connection.execute(
            text(f"ALTER TABLE {probe} ADD CONSTRAINT probe_{index} CHECK ({constraint.sqltext})")
        )
    return _database_check_definitions(connection, probe)


def test_migrations_produce_exactly_the_models_schema(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        differences = compare_metadata(context, Base.metadata)

    assert differences == []


# compare_metadata does not compare CHECK constraints, so they get their own tests.
@pytest.mark.parametrize("table", STORE_TABLES)
def test_check_constraint_names_match_the_models(migrated_engine: Engine, table: str) -> None:
    in_database = {c["name"] for c in inspect(migrated_engine).get_check_constraints(table)}

    assert in_database == {str(c.name) for c in _model_check_constraints(table)}


@pytest.mark.parametrize("table", STORE_TABLES)
def test_check_constraint_expressions_match_the_models(migrated_engine: Engine, table: str) -> None:
    connection = migrated_engine.connect()
    try:
        in_database = _database_check_definitions(connection, table)
        from_models = _normalised_model_check_definitions(connection, table)
    finally:
        # The probe table lives only inside this transaction.
        connection.rollback()
        connection.close()

    assert in_database == from_models


def test_migrations_create_every_store_table(migrated_engine: Engine) -> None:
    assert _table_names(migrated_engine) == set(STORE_TABLES) | {"alembic_version"}


def test_migrations_live_in_backend_migrations_with_a_single_head(alembic_config: Config) -> None:
    scripts = ScriptDirectory.from_config(alembic_config)

    assert Path(scripts.dir).resolve() == REPO_ROOT / "backend" / "migrations"
    assert len(scripts.get_heads()) == 1


def test_downgrade_to_base_removes_every_table_and_upgrade_restores_them(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    try:
        command.downgrade(alembic_config, "base")
        assert _table_names(migrated_engine) - {"alembic_version"} == set()
    finally:
        # Later tests share this database, so the schema must be back whatever happened.
        command.upgrade(alembic_config, "head")

    assert _table_names(migrated_engine) == set(STORE_TABLES) | {"alembic_version"}


@pytest.mark.parametrize(
    ("table", "column"),
    [("order_items", "unit_price_cents"), ("order_items", "quantity"), ("refunds", "amount_cents")],
)
def test_money_and_quantity_columns_are_integers(
    migrated_engine: Engine, table: str, column: str
) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns(table)}

    assert isinstance(columns[column]["type"], Integer)


def test_database_rejects_an_unknown_order_status(migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        connection.execute(text("UPDATE orders SET status = 'lost' WHERE id = 1001"))


@pytest.mark.parametrize("amount", [0, -100])
def test_database_rejects_a_non_positive_refund(migrated_engine: Engine, amount: int) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        connection.execute(
            text(
                "INSERT INTO refunds (order_id, amount_cents, reason, approved_by) "
                "VALUES (1001, :amount, 'test', 'agent')"
            ),
            {"amount": amount},
        )


def test_database_rejects_an_unknown_refund_approver(migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        connection.execute(
            text(
                "INSERT INTO refunds (order_id, amount_cents, reason, approved_by) "
                "VALUES (1001, 100, 'test', 'manager')"
            )
        )


def test_database_rejects_a_duplicate_customer_email(migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        connection.execute(
            text(
                "INSERT INTO customers (id, name, email, created_at) "
                "VALUES (2, 'Imposter', 'ada@example.com', :now)"
            ),
            {"now": NOW},
        )


def test_refund_created_at_defaults_to_now(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        created_at = connection.execute(
            text(
                "INSERT INTO refunds (order_id, amount_cents, reason, approved_by) "
                "VALUES (1001, 100, 'test', 'agent') RETURNING created_at"
            )
        ).scalar_one()

    assert created_at is not None
    assert created_at.tzinfo is not None


# Migration 0002 (feature 05): tickets.handoff and the ticket_notes table


def _column_names(engine: Engine, table: str) -> set[str]:
    return {c["name"] for c in inspect(engine).get_columns(table)}


def _insert_ticket(connection: Connection) -> None:
    connection.execute(
        text(
            "INSERT INTO tickets (id, customer_id, status, reason, summary) "
            "VALUES (1, 1, 'open', 'customer_asked', 'Wants a person.')"
        )
    )


def _current_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def test_tickets_have_a_nullable_handoff_jsonb_column(migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns("tickets")}

    assert "handoff" in columns
    assert columns["handoff"]["nullable"] is True
    assert str(columns["handoff"]["type"]).upper() == "JSONB"


def test_ticket_notes_table_has_the_planned_columns(migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns("ticket_notes")}

    assert set(columns) == {"id", "ticket_id", "body", "created_at"}
    assert columns["ticket_id"]["nullable"] is False
    assert columns["body"]["nullable"] is False


def test_ticket_notes_reference_tickets(migrated_engine: Engine) -> None:
    keys = inspect(migrated_engine).get_foreign_keys("ticket_notes")

    assert [(k["constrained_columns"], k["referred_table"]) for k in keys] == [
        (["ticket_id"], "tickets")
    ]


def test_ticket_notes_are_indexed_by_ticket(migrated_engine: Engine) -> None:
    indexes = {i["name"]: i for i in inspect(migrated_engine).get_indexes("ticket_notes")}

    assert indexes["ix_ticket_notes_ticket_id"]["column_names"] == ["ticket_id"]


def test_note_created_at_defaults_to_now(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        _insert_ticket(connection)
        created_at = connection.execute(
            text("INSERT INTO ticket_notes (ticket_id, body) VALUES (1, 'n') RETURNING created_at")
        ).scalar_one()

    assert created_at is not None
    assert created_at.tzinfo is not None


def test_database_rejects_a_note_for_an_unknown_ticket(migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), migrated_engine.begin() as connection:
        connection.execute(text("INSERT INTO ticket_notes (ticket_id, body) VALUES (999, 'n')"))


def test_downgrading_0002_removes_handoff_and_notes_and_upgrading_restores_them(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    try:
        # Named rather than "-1": migration 0003 (feature 12) now sits on top of 0002.
        command.downgrade(alembic_config, "0001")
        assert _current_revision(migrated_engine) == "0001"
        assert "ticket_notes" not in _table_names(migrated_engine)
        assert "handoff" not in _column_names(migrated_engine, "tickets")
        # The staff table comes from 0003, so it is gone too.
        assert _table_names(migrated_engine) == (set(STORE_TABLES) - {"ticket_notes", "staff"}) | {
            "alembic_version"
        }
    finally:
        # Later tests share this database, so the schema must be back whatever happened.
        command.upgrade(alembic_config, "head")

    assert "ticket_notes" in _table_names(migrated_engine)
    assert "handoff" in _column_names(migrated_engine, "tickets")


def test_upgrading_to_0002_keeps_existing_tickets_with_a_null_handoff(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    try:
        command.downgrade(alembic_config, "0001")
        with migrated_engine.begin() as connection:
            _insert_customer_and_order(connection)
            _insert_ticket(connection)
    finally:
        command.upgrade(alembic_config, "head")

    with migrated_engine.connect() as connection:
        rows = connection.execute(text("SELECT id, summary, handoff FROM tickets")).all()
    assert [tuple(r) for r in rows] == [(1, "Wants a person.", None)]


def test_downgrading_0002_keeps_tickets_and_drops_their_notes(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        _insert_ticket(connection)
        connection.execute(text('UPDATE tickets SET handoff = \'{"source": "model"}\''))
        connection.execute(text("INSERT INTO ticket_notes (ticket_id, body) VALUES (1, 'n')"))
    try:
        command.downgrade(alembic_config, "0001")
        with migrated_engine.connect() as connection:
            remaining = connection.execute(text("SELECT id FROM tickets")).scalars().all()
        assert remaining == [1]
    finally:
        command.upgrade(alembic_config, "head")


# Migration 0004 (feature 24): refunds.idempotency_key

KEY_CONSTRAINT = "uq_refunds_idempotency_key"


def _insert_refund(connection: Connection, refund_id: int) -> None:
    connection.execute(
        text(
            "INSERT INTO refunds (id, order_id, amount_cents, reason, approved_by) "
            "VALUES (:id, 1001, 100, 'test', 'agent')"
        ),
        {"id": refund_id},
    )


def _set_key(connection: Connection, refund_id: int, key: str) -> None:
    connection.execute(
        text("UPDATE refunds SET idempotency_key = :key WHERE id = :id"),
        {"key": key, "id": refund_id},
    )


def test_refunds_have_a_nullable_idempotency_key_column(migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(migrated_engine).get_columns("refunds")}

    assert "idempotency_key" in columns
    assert columns["idempotency_key"]["nullable"] is True
    assert str(columns["idempotency_key"]["type"]) == "VARCHAR(64)"


def test_idempotency_key_has_one_named_unique_constraint(migrated_engine: Engine) -> None:
    constraints = inspect(migrated_engine).get_unique_constraints("refunds")

    assert [(c["name"], c["column_names"]) for c in constraints] == [
        (KEY_CONSTRAINT, ["idempotency_key"])
    ]


def test_database_rejects_a_second_refund_with_the_same_key(migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError, match=KEY_CONSTRAINT), migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        for refund_id in (1, 2):
            _insert_refund(connection, refund_id)
            _set_key(connection, refund_id, "same-key-for-both")


def test_upgrading_to_0004_keeps_existing_refunds_with_a_null_key(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    try:
        command.downgrade(alembic_config, "0003")
        with migrated_engine.begin() as connection:
            _insert_customer_and_order(connection)
            _insert_refund(connection, 1)
            _insert_refund(connection, 2)
    finally:
        # Later tests share this database, so the schema must be back whatever happened.
        command.upgrade(alembic_config, "head")

    with migrated_engine.connect() as connection:
        rows = connection.execute(
            text("SELECT id, amount_cents, idempotency_key FROM refunds ORDER BY id")
        ).all()
    assert [tuple(r) for r in rows] == [(1, 100, None), (2, 100, None)]


def test_downgrading_0004_keeps_refunds_and_drops_their_keys(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    with migrated_engine.begin() as connection:
        _insert_customer_and_order(connection)
        _insert_refund(connection, 1)
        _set_key(connection, 1, "a-key-that-is-lost")
    try:
        command.downgrade(alembic_config, "0003")
        assert _current_revision(migrated_engine) == "0003"
        assert "idempotency_key" not in _column_names(migrated_engine, "refunds")
        assert inspect(migrated_engine).get_unique_constraints("refunds") == []
        with migrated_engine.connect() as connection:
            remaining = connection.execute(text("SELECT id FROM refunds")).scalars().all()
        assert remaining == [1]
    finally:
        command.upgrade(alembic_config, "head")
