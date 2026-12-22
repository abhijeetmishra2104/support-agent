"""The agent database's schema comes only from the migrations in `agent/migrations/`.

Since feature 06 the `memories` table's model lives in `agent/memory/models.py`; it joins
`Base.metadata` only once imported, so the tests that compare the database with the models
import it first (the `memory_models` fixture).
"""

import importlib
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, Connection, Engine, Integer, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from agent.models import Base
from tests.integration.agent.conftest import AGENT_TABLES

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def memory_models() -> None:
    """Register the memories table on Base.metadata, as agent/migrations/env.py does."""
    importlib.import_module("agent.memory.models")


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


def test_agent_migrations_produce_exactly_the_models_schema(
    agent_migrated_engine: Engine, memory_models: None
) -> None:
    with agent_migrated_engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        differences = compare_metadata(context, Base.metadata)

    assert differences == []


def test_agent_migrations_create_every_agent_table(agent_migrated_engine: Engine) -> None:
    assert _table_names(agent_migrated_engine) == set(AGENT_TABLES) | {"alembic_version"}


@pytest.mark.parametrize("table", AGENT_TABLES)
def test_check_constraint_names_match_the_models(
    agent_migrated_engine: Engine, memory_models: None, table: str
) -> None:
    in_database = {c["name"] for c in inspect(agent_migrated_engine).get_check_constraints(table)}

    assert in_database == {str(c.name) for c in _model_check_constraints(table)}


@pytest.mark.parametrize("table", AGENT_TABLES)
def test_check_constraint_expressions_match_the_models(
    agent_migrated_engine: Engine, memory_models: None, table: str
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


# Feature 05: conversation tickets and the purpose of each model call


def _insert_ticket_row(
    connection: Connection, conversation_id: int, ticket_id: int, *, closed: bool = False
) -> None:
    connection.execute(
        text(
            "INSERT INTO conversation_tickets (conversation_id, ticket_id, closed_at) "
            "VALUES (:conversation_id, :ticket_id, CASE WHEN :closed THEN now() END)"
        ),
        {"conversation_id": conversation_id, "ticket_id": ticket_id, "closed": closed},
    )


def test_conversation_tickets_has_the_planned_columns(agent_migrated_engine: Engine) -> None:
    columns = {
        c["name"]: c for c in inspect(agent_migrated_engine).get_columns("conversation_tickets")
    }

    assert set(columns) == {"id", "conversation_id", "ticket_id", "created_at", "closed_at"}
    assert columns["ticket_id"]["nullable"] is False
    assert columns["conversation_id"]["nullable"] is False
    assert columns["closed_at"]["nullable"] is True


def test_one_open_ticket_per_conversation_is_enforced_by_a_partial_unique_index(
    agent_migrated_engine: Engine,
) -> None:
    indexes = {
        i["name"]: i for i in inspect(agent_migrated_engine).get_indexes("conversation_tickets")
    }
    index = indexes["uq_conversation_tickets_one_open"]

    assert index["unique"] is True
    assert index["column_names"] == ["conversation_id"]
    where = str(index.get("dialect_options", {}).get("postgresql_where", "")).lower()
    assert "closed_at is null" in where


def test_a_second_open_ticket_row_for_a_conversation_is_rejected(
    agent_migrated_engine: Engine,
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_ticket_row(connection, conversation_id, 1)
        _insert_ticket_row(connection, conversation_id, 2)


def test_a_closed_ticket_row_and_an_open_one_may_coexist(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_ticket_row(connection, conversation_id, 1, closed=True)
        _insert_ticket_row(connection, conversation_id, 2, closed=True)
        _insert_ticket_row(connection, conversation_id, 3)
        count = connection.execute(text("SELECT count(*) FROM conversation_tickets")).scalar_one()

    assert count == 3


def test_two_conversations_may_each_have_an_open_ticket(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        _insert_ticket_row(connection, _insert_conversation(connection, 1), 1)
        _insert_ticket_row(connection, _insert_conversation(connection, 2), 2)


def test_a_store_ticket_is_linked_to_one_conversation_only(agent_migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        _insert_ticket_row(connection, _insert_conversation(connection, 1), 5, closed=True)
        _insert_ticket_row(connection, _insert_conversation(connection, 1), 5, closed=True)


def test_deleting_a_conversation_deletes_its_ticket_rows(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_ticket_row(connection, conversation_id, 1)
        connection.execute(
            text("DELETE FROM conversations WHERE id = :id"), {"id": conversation_id}
        )
        remaining = connection.execute(
            text("SELECT count(*) FROM conversation_tickets")
        ).scalar_one()

    assert remaining == 0


def test_model_call_purpose_defaults_to_turn(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id)
        purpose = connection.execute(text("SELECT purpose FROM model_calls")).scalar_one()

    assert purpose == "turn"


def test_model_call_purpose_accepts_handoff(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id, purpose="handoff")
        purpose = connection.execute(text("SELECT purpose FROM model_calls")).scalar_one()

    assert purpose == "handoff"


@pytest.mark.parametrize("purpose", ["judge", "", "TURN"])
def test_database_rejects_an_unknown_model_call_purpose(
    agent_migrated_engine: Engine, purpose: str
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id, purpose=purpose)


def test_downgrading_to_0001_removes_the_handoff_schema_and_upgrade_restores_it(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    try:
        command.downgrade(agent_alembic_config, "0001")
        assert "conversation_tickets" not in _table_names(agent_migrated_engine)
        columns = {c["name"] for c in inspect(agent_migrated_engine).get_columns("model_calls")}
        assert "purpose" not in columns
    finally:
        command.upgrade(agent_alembic_config, "head")

    assert _table_names(agent_migrated_engine) == set(AGENT_TABLES) | {"alembic_version"}


# Feature 06: memories, and the end of a conversation


def _columns(engine: Engine, table: str) -> dict[str, dict[str, Any]]:
    return {c["name"]: dict(c) for c in inspect(engine).get_columns(table)}


def _insert_memory(connection: Connection, **overrides: object) -> int:
    values: dict[str, object] = {
        "customer_id": 1,
        "type": "preference",
        "text": "The customer prefers email.",
        "status": "active",
        "superseded_by": None,
    }
    values.update(overrides)
    memory_id: int = connection.execute(
        text(
            "INSERT INTO memories (customer_id, type, text, embedding, status, superseded_by)"
            " VALUES (:customer_id, :type, :text,"
            " CAST(array_fill(0.01, ARRAY[768]) AS vector), :status, :superseded_by)"
            " RETURNING id"
        ),
        values,
    ).scalar_one()
    return memory_id


def test_revision_0003_follows_0002(agent_alembic_config: Config) -> None:
    # Feature 11 moved the head on to 0004 (see below); 0003 still follows 0002.
    scripts = ScriptDirectory.from_config(agent_alembic_config)

    revision = scripts.get_revision("0003")
    assert revision is not None
    assert revision.down_revision == "0002"


def test_the_vector_extension_is_installed(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.connect() as connection:
        installed = connection.execute(
            text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()

    assert installed == 1


def test_memories_has_the_planned_columns(agent_migrated_engine: Engine) -> None:
    columns = _columns(agent_migrated_engine, "memories")

    assert set(columns) == {
        "id",
        "customer_id",
        "type",
        "text",
        "embedding",
        "source_conversation_id",
        "status",
        "superseded_by",
        "created_at",
    }
    nullable = {name for name, column in columns.items() if column["nullable"]}
    assert nullable == {"source_conversation_id", "superseded_by"}


def test_memory_embeddings_have_768_dimensions(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.connect() as connection:
        type_name = connection.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
                " WHERE attrelid = 'memories'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()

    assert type_name == "vector(768)"


def test_memories_are_indexed_by_customer_and_status_and_by_embedding(
    agent_migrated_engine: Engine,
) -> None:
    with agent_migrated_engine.connect() as connection:
        definitions: dict[str, str] = dict(
            connection.execute(
                text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'memories'")
            ).all()
        )

    assert "(customer_id, status)" in definitions["ix_memories_customer_id_status"]
    embedding_index = definitions["ix_memories_embedding"].lower()
    assert "using hnsw" in embedding_index
    assert "vector_cosine_ops" in embedding_index


def test_a_new_memory_is_active_and_timestamped(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO memories (customer_id, type, text, embedding) VALUES"
                " (1, 'issue', 'The customer lives in Pune.',"
                " CAST(array_fill(0.01, ARRAY[768]) AS vector))"
            )
        )
        status, created_at = connection.execute(
            text("SELECT status, created_at FROM memories")
        ).one()

    assert status == "active"
    assert created_at is not None


@pytest.mark.parametrize(
    "overrides",
    [
        {"type": "permission"},
        {"status": "deleted"},
        {"customer_id": 0},
        {"customer_id": -1},
        {"text": ""},
        {"text": "x" * 301},
    ],
    ids=["type", "status", "customer-zero", "customer-negative", "empty-text", "long-text"],
)
def test_database_rejects_an_impossible_memory(
    agent_migrated_engine: Engine, overrides: dict[str, object]
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        _insert_memory(connection, **overrides)


def test_a_memory_of_300_characters_is_accepted(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        _insert_memory(connection, text="x" * 300)


def test_an_active_memory_cannot_point_to_a_replacement(agent_migrated_engine: Engine) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        newer = _insert_memory(connection)
        _insert_memory(connection, status="active", superseded_by=newer)


def test_a_superseded_memory_points_to_its_replacement(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        newer = _insert_memory(connection, text="The customer lives in Berlin.")
        _insert_memory(connection, status="superseded", superseded_by=newer)


def test_a_wrong_sized_embedding_is_rejected(agent_migrated_engine: Engine) -> None:
    with pytest.raises(DBAPIError), agent_migrated_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO memories (customer_id, type, text, embedding) VALUES"
                " (1, 'issue', 'The customer lives in Pune.',"
                " CAST(array_fill(0.01, ARRAY[767]) AS vector))"
            )
        )


def test_deleting_a_conversation_keeps_its_memories_without_the_link(
    agent_migrated_engine: Engine,
) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        memory_id = _insert_memory(connection)
        connection.execute(
            text("UPDATE memories SET source_conversation_id = :c WHERE id = :m"),
            {"c": conversation_id, "m": memory_id},
        )
        connection.execute(
            text("DELETE FROM conversations WHERE id = :id"), {"id": conversation_id}
        )
        source = connection.execute(
            text("SELECT source_conversation_id FROM memories WHERE id = :m"), {"m": memory_id}
        ).scalar_one()

    assert source is None


def test_conversations_have_the_end_and_memory_mode_columns(agent_migrated_engine: Engine) -> None:
    columns = _columns(agent_migrated_engine, "conversations")

    assert {
        "ended_at",
        "end_reason",
        "memory_mode",
        "context_memory_ids",
        "history_conversation_ids",
    } <= set(columns)
    assert columns["ended_at"]["nullable"] is True
    assert columns["end_reason"]["nullable"] is True
    assert columns["context_memory_ids"]["nullable"] is True
    assert columns["memory_mode"]["nullable"] is False
    assert columns["history_conversation_ids"]["nullable"] is False


def test_a_new_conversation_is_open_in_memories_mode(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        row = connection.execute(
            text(
                "SELECT ended_at, end_reason, memory_mode, context_memory_ids,"
                " history_conversation_ids FROM conversations WHERE id = :id"
            ),
            {"id": conversation_id},
        ).one()

    assert tuple(row) == (None, None, "memories", None, [])


@pytest.mark.parametrize(
    "assignment",
    [
        "ended_at = now()",
        "end_reason = 'requested'",
        "ended_at = now(), end_reason = 'timeout'",
        "memory_mode = 'both'",
    ],
    ids=["ended-without-reason", "reason-without-end", "unknown-reason", "unknown-mode"],
)
def test_database_rejects_an_impossible_conversation_end(
    agent_migrated_engine: Engine, assignment: str
) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        # The assignments are constants in this file, never input.
        connection.execute(
            text(f"UPDATE conversations SET {assignment} WHERE id = :id"), {"id": conversation_id}
        )


@pytest.mark.parametrize("reason", ["requested", "idle", "migrated"])
def test_each_planned_end_reason_is_accepted(agent_migrated_engine: Engine, reason: str) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        connection.execute(
            text("UPDATE conversations SET ended_at = now(), end_reason = :r WHERE id = :id"),
            {"r": reason, "id": conversation_id},
        )


@pytest.mark.parametrize("purpose", ["memory", "embedding"])
def test_model_call_purpose_accepts_memory_and_embedding(
    agent_migrated_engine: Engine, purpose: str
) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id, purpose=purpose)


def test_downgrading_to_0002_removes_the_memory_schema_and_upgrade_restores_it(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    try:
        command.downgrade(agent_alembic_config, "0002")
        assert "memories" not in _table_names(agent_migrated_engine)
        columns = set(_columns(agent_migrated_engine, "conversations"))
        assert columns.isdisjoint(
            {
                "ended_at",
                "end_reason",
                "memory_mode",
                "context_memory_ids",
                "history_conversation_ids",
            }
        )
        with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
            _insert_model_call(connection, _insert_conversation(connection), purpose="memory")
    finally:
        command.upgrade(agent_alembic_config, "head")

    assert _table_names(agent_migrated_engine) == set(AGENT_TABLES) | {"alembic_version"}


def test_downgrading_with_memory_and_embedding_calls_saved_removes_those_calls(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _insert_model_call(connection, conversation_id, purpose="turn")
        _insert_model_call(connection, conversation_id, purpose="memory")
        _insert_model_call(connection, conversation_id, purpose="embedding")
    try:
        command.downgrade(agent_alembic_config, "0002")
        with agent_migrated_engine.connect() as connection:
            purposes = connection.execute(text("SELECT purpose FROM model_calls")).scalars().all()
        assert purposes == ["turn"]
    finally:
        command.upgrade(agent_alembic_config, "head")


def test_upgrading_marks_conversations_that_already_exist_as_migrated(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    # Without this backfill the idle sweep would extract every old conversation at once.
    try:
        command.downgrade(agent_alembic_config, "0002")
        with agent_migrated_engine.begin() as connection:
            conversation_id = _insert_conversation(connection)
    finally:
        command.upgrade(agent_alembic_config, "head")

    with agent_migrated_engine.connect() as connection:
        ended_at, reason = connection.execute(
            text("SELECT ended_at, end_reason FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).one()
    assert ended_at is not None
    assert reason == "migrated"


# Feature 11: memory_mode "off", the ablation's eval-only mode


def _set_mode(connection: Connection, conversation_id: int, mode: str) -> None:
    connection.execute(
        text("UPDATE conversations SET memory_mode = :mode WHERE id = :id"),
        {"mode": mode, "id": conversation_id},
    )


def _modes(engine: Engine) -> dict[int, str]:
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT id, memory_mode FROM conversations")).all()
    return {int(row[0]): str(row[1]) for row in rows}


def test_the_head_revision_is_0004_after_0003(agent_alembic_config: Config) -> None:
    scripts = ScriptDirectory.from_config(agent_alembic_config)

    assert scripts.get_heads() == ["0004"]
    revision = scripts.get_revision("0004")
    assert revision is not None
    assert revision.down_revision == "0003"


@pytest.mark.parametrize("mode", ["memories", "full_history", "off"])
def test_each_memory_mode_is_accepted(agent_migrated_engine: Engine, mode: str) -> None:
    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _set_mode(connection, conversation_id, mode)

    assert _modes(agent_migrated_engine) == {conversation_id: mode}


@pytest.mark.parametrize("mode", ["other", "OFF", "", "both"])
def test_database_rejects_an_unknown_memory_mode(agent_migrated_engine: Engine, mode: str) -> None:
    with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _set_mode(connection, conversation_id, mode)


def test_downgrading_to_0003_turns_memory_off_rows_into_full_history(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    with agent_migrated_engine.begin() as connection:
        off = _insert_conversation(connection)
        _set_mode(connection, off, "off")
        memories = _insert_conversation(connection)
        full_history = _insert_conversation(connection)
        _set_mode(connection, full_history, "full_history")
    try:
        command.downgrade(agent_alembic_config, "0003")
        modes = _modes(agent_migrated_engine)
        # Before 0004 the constraint allows only the two older modes.
        with pytest.raises(IntegrityError), agent_migrated_engine.begin() as connection:
            _set_mode(connection, memories, "off")
    finally:
        command.upgrade(agent_alembic_config, "head")

    assert modes == {off: "full_history", memories: "memories", full_history: "full_history"}


def test_upgrading_from_0003_allows_memory_off_again(
    agent_migrated_engine: Engine, agent_alembic_config: Config
) -> None:
    try:
        command.downgrade(agent_alembic_config, "0003")
    finally:
        command.upgrade(agent_alembic_config, "head")

    with agent_migrated_engine.begin() as connection:
        conversation_id = _insert_conversation(connection)
        _set_mode(connection, conversation_id, "off")

    assert _modes(agent_migrated_engine) == {conversation_id: "off"}
