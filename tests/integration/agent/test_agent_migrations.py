"""The agent database's schema comes only from the migrations in `agent/migrations/`."""

from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, Connection, Engine, Integer, inspect, text
from sqlalchemy.exc import IntegrityError

from agent.models import Base
from tests.integration.agent.conftest import AGENT_TABLES

REPO_ROOT = Path(__file__).resolve().parents[3]


def _table_names(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names())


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
    """Let Postgres rewrite each model CHECK the way it stores one, so texts compare exactly."""
    probe = f"check_probe_{table}"
    # Table names come from Base.metadata, not from input, so interpolation is safe here.
    connection.execute(text(f"CREATE TEMP TABLE {probe} (LIKE {table})"))
    for index, constraint in enumerate(_model_check_constraints(table)):
        connection.execute(
            text(f"ALTER TABLE {probe} ADD CONSTRAINT probe_{index} CHECK ({constraint.sqltext})")
        )
    return _database_check_definitions(connection, probe)


def _insert_conversation(connection: Connection, customer_id: int = 1) -> int:
    conversation_id: int = connection.execute(
        text("INSERT INTO conversations (customer_id) VALUES (:customer_id) RETURNING id"),
        {"customer_id": customer_id},
    ).scalar_one()
    return conversation_id


def _insert_model_call(connection: Connection, conversation_id: int, **overrides: object) -> None:
    values: dict[str, object] = {
        "conversation_id": conversation_id,
        "model": "fake-model",
        "attempt": 1,
        "status": "ok",
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_input_tokens": 0,
        "latency_ms": 100,
    }
    values.update(overrides)
    columns = ", ".join(values)
    placeholders = ", ".join(f":{name}" for name in values)
    connection.execute(text(f"INSERT INTO model_calls ({columns}) VALUES ({placeholders})"), values)


def test_agent_migrations_produce_exactly_the_models_schema(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        differences = compare_metadata(context, Base.metadata)

    assert differences == []


def test_agent_migrations_create_every_agent_table(agent_migrated_engine: Engine) -> None:
    assert _table_names(agent_migrated_engine) == set(AGENT_TABLES) | {"alembic_version"}


@pytest.mark.parametrize("table", AGENT_TABLES)
def test_check_constraint_names_match_the_models(agent_migrated_engine: Engine, table: str) -> None:
    in_database = {c["name"] for c in inspect(agent_migrated_engine).get_check_constraints(table)}

    assert in_database == {str(c.name) for c in _model_check_constraints(table)}


@pytest.mark.parametrize("table", AGENT_TABLES)
def test_check_constraint_expressions_match_the_models(
    agent_migrated_engine: Engine, table: str
) -> None:
    connection = agent_migrated_engine.connect()
    try:
        in_database = _database_check_definitions(connection, table)
        from_models = _normalised_model_check_definitions(connection, table)
    finally:
        # The probe table lives only inside this transaction.
        connection.rollback()
        connection.close()

    assert in_database == from_models


def test_agent_migrations_live_in_agent_migrations_with_a_single_head(
    agent_alembic_config: Config,
) -> None:
    scripts = ScriptDirectory.from_config(agent_alembic_config)

    assert Path(scripts.dir).resolve() == REPO_ROOT / "agent" / "migrations"
    assert len(scripts.get_heads()) == 1


def test_downgrade_to_base_removes_every_agent_table_and_upgrade_restores_them(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    try:
        command.downgrade(agent_alembic_config, "base")
        assert _table_names(agent_migrated_engine) - {"alembic_version"} == set()
    finally:
        # Later tests share this database, so the schema must be back whatever happened.
        command.upgrade(agent_alembic_config, "head")

    assert _table_names(agent_migrated_engine) == set(AGENT_TABLES) | {"alembic_version"}


def test_cached_input_tokens_is_a_nullable_integer(agent_migrated_engine: Engine) -> None:
    columns = {c["name"]: c for c in inspect(agent_migrated_engine).get_columns("model_calls")}

    assert isinstance(columns["cached_input_tokens"]["type"], Integer)
    assert columns["cached_input_tokens"]["nullable"] is True


def test_tools_requested_defaults_to_an_empty_json_list(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id)
        tools = connection.execute(text("SELECT tools_requested FROM model_calls")).scalar_one()

    assert tools == []


def test_failed_call_rows_accept_null_tokens(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(
            connection,
            conversation_id,
            status="error",
            error_type="RateLimitError",
            input_tokens=None,
            output_tokens=None,
            cached_input_tokens=None,
        )
        count = connection.execute(text("SELECT count(*) FROM model_calls")).scalar_one()

    assert count == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_tokens": -1},
        {"output_tokens": -1},
        {"cached_input_tokens": -1},
        {"latency_ms": -1},
        {"attempt": 0},
        {"status": "retrying"},
    ],
)
def test_database_rejects_an_impossible_model_call(
    agent_migrated_engine: Engine, overrides: dict[str, object]
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id, **overrides)


def test_database_rejects_an_unknown_message_kind(agent_migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, kind, item) "
                "VALUES (:id, 'system', CAST('{}' AS jsonb))"
            ),
            {"id": conversation_id},
        )


@pytest.mark.parametrize("customer_id", [0, -1])
def test_database_rejects_a_conversation_without_a_real_customer_id(
    agent_migrated_engine: Engine, customer_id: int
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        _insert_conversation(connection, customer_id)


def test_deleting_a_conversation_deletes_its_messages_and_model_calls(
    agent_migrated_engine: Engine,
) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        connection.execute(
            text(
                "INSERT INTO messages (conversation_id, kind, item) "
                "VALUES (:id, 'user', CAST('{\"role\": \"user\"}' AS jsonb))"
            ),
            {"id": conversation_id},
        )
        _insert_model_call(connection, conversation_id)
        connection.execute(
            text("DELETE FROM conversations WHERE id = :id"), {"id": conversation_id}
        )
        remaining = connection.execute(
            text("SELECT (SELECT count(*) FROM messages) + (SELECT count(*) FROM model_calls)")
        ).scalar_one()

    assert remaining == 0
