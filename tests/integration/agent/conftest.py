"""Agent integration fixtures: a real `agent_test` database migrated by Alembic, and an
agent API wired to a scripted model and a fake store.

The schema is rebuilt once per session from the agent's migrations, never with
`create_all`, so these tests also prove the migrations are complete. Every test starts from
empty tables. The store fixtures in the parent conftest still apply, and their advisory
lock also serialises runs on this database.

Agent modules that this feature adds are imported inside the fixtures: a conftest that
fails to import would stop the whole run, not just the agent tests.

Since feature 06 the service is built with memory: a `Memories` over the same scripted
model (extraction and add/update/skip decisions reuse the agent's model) and a hashing
embedder that never calls a model. Tests that need another embedder build their client
with `embedder=`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import httpx2
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from agent.config import AgentSettings
from agent.db import make_engine, make_sessionmaker
from tests.agent_fakes import (
    FAKE_MODEL,
    STORE_BASE_URL,
    FakeStore,
    HashingEmbedder,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    store_client,
)
from tests.agent_sessions import TEST_SESSION_SECRET
from tests.conftest import STORE_TEST_SERVICE_TOKEN
from tests.integration.databases import ensure_database_exists, make_alembic_config

if TYPE_CHECKING:
    from agent.llm import EmbeddingClient, ModelCallRecord
    from agent.memory import Memories
    from agent.service import AgentService

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ALEMBIC_INI = REPO_ROOT / "agent" / "alembic.ini"
DEFAULT_AGENT_TEST_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/agent_test"
AGENT_TABLES: tuple[str, ...] = (
    "conversations",
    "messages",
    "model_calls",
    "conversation_tickets",
    "memories",
)
# conversation_tickets references conversations, so CASCADE empties it and restarts its ids
# along with the tables named here.
TRUNCATED_TABLES: tuple[str, ...] = ("conversations", "messages", "model_calls", "memories")
TODAY = date(2026, 12, 11)
# The agent app only answers requests for its own host names.
AGENT_BASE_URL = "http://localhost"


@pytest.fixture(scope="session")
def agent_test_db_url() -> str:
    url = os.environ.get("TEST_AGENT_DATABASE_URL", DEFAULT_AGENT_TEST_DATABASE_URL)
    ensure_database_exists(url)
    return url


@pytest.fixture
def agent_alembic_config(agent_test_db_url: str) -> Config:
    return make_alembic_config(AGENT_ALEMBIC_INI, agent_test_db_url)


@pytest.fixture(scope="session")
def agent_migrated_engine(agent_test_db_url: str, exclusive_test_run: None) -> Iterator[Engine]:
    engine = create_engine(agent_test_db_url, connect_args={"connect_timeout": 5})
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    command.upgrade(make_alembic_config(AGENT_ALEMBIC_INI, agent_test_db_url), "head")
    yield engine
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_agent_db(agent_migrated_engine: Engine) -> None:
    with agent_migrated_engine.begin() as connection:
        # A leaked open transaction would make TRUNCATE wait forever; fail fast instead.
        connection.execute(text("SET LOCAL lock_timeout = '5s'"))
        # Only tables the migrations made: a table named here before its migration exists
        # must fail the tests about it, not every agent test. test_agent_migrations checks
        # that every table is created.
        existing = set(
            connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            ).scalars()
        )
        tables = [table for table in TRUNCATED_TABLES if table in existing]
        connection.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))


@pytest.fixture(scope="session")
def agent_app_engine(agent_test_db_url: str, agent_migrated_engine: Engine) -> Iterator[Engine]:
    # Built the way the service builds its own, so tests see UTC sessions and hidden params.
    engine = make_engine(agent_test_db_url)
    yield engine
    engine.dispose()


@pytest.fixture
def agent_sessions(agent_app_engine: Engine) -> sessionmaker[Session]:
    return make_sessionmaker(agent_app_engine)


@pytest.fixture
def agent_settings(agent_test_db_url: str) -> AgentSettings:
    # Feature 12: the routes take the customer from a session cookie signed with this
    # secret; tests sign in with `tests.agent_sessions.signed_in_as`.
    return AgentSettings(
        database_url=agent_test_db_url,
        backend_url=STORE_BASE_URL,
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
        session_secret=TEST_SESSION_SECRET,
        store_service_token=STORE_TEST_SERVICE_TOKEN,
    )


@pytest.fixture
def scripted_model() -> ScriptedModel:
    """Starts with no steps; each test scripts what the model says with `.extend(...)`."""
    return ScriptedModel()


@pytest.fixture
def fake_store() -> FakeStore:
    return default_store()


@pytest.fixture
def model_sleep() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def hashing_embedder() -> HashingEmbedder:
    """The embedding client the service and `agent_memories` use unless a test picks another."""
    return HashingEmbedder()


def database_call_recorder(
    sessions: sessionmaker[Session],
) -> Callable[[int, ModelCallRecord, Literal["memory", "embedding"]], None]:
    """Saves memory and embedding calls in `model_calls` under the conversation they serve."""
    from agent.conversations import DbTurnRecorder

    def record(
        conversation_id: int, record: ModelCallRecord, purpose: Literal["memory", "embedding"]
    ) -> None:
        DbTurnRecorder(sessions, conversation_id).add_model_call(record, purpose)

    return record


def build_memories(
    sessions: sessionmaker[Session],
    model: ScriptedModel,
    embedding_client: EmbeddingClient,
    sleep: RecordingSleep,
) -> Memories:
    from agent.memory import Memories
    from agent.memory.embeddings import Embedder

    return Memories(
        sessions=sessions,
        model=model,
        embedder=Embedder(embedding_client),
        record_call=database_call_recorder(sessions),
        sleep=sleep,
        clock=StepClock(),
    )


class AgentClientFactory(Protocol):
    def __call__(
        self,
        store_transport: httpx2.BaseTransport,
        *,
        raise_server_exceptions: bool = True,
        embedder: EmbeddingClient | None = None,
        enable_eval_modes: bool = True,
    ) -> TestClient: ...


def build_agent_service(
    sessions: sessionmaker[Session],
    model: ScriptedModel,
    store_transport: httpx2.BaseTransport,
    sleep: RecordingSleep,
    embedder: EmbeddingClient | None = None,
    *,
    enable_eval_modes: bool = True,
) -> AgentService:
    """The service under test. Eval modes (full-history conversations) are on by default
    here, as on the local eval stack; tests of the switch itself turn them off."""
    from agent.service import AgentService

    memories = build_memories(
        sessions, model, embedder if embedder is not None else HashingEmbedder(), sleep
    )
    return AgentService(
        sessions=sessions,
        model=model,
        store=store_client(store_transport),
        sleep=sleep,
        clock=StepClock(),
        today=lambda: TODAY,
        memories=memories,
        enable_eval_modes=enable_eval_modes,
    )


@pytest.fixture
def agent_memories(
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    hashing_embedder: HashingEmbedder,
    model_sleep: RecordingSleep,
) -> Memories:
    """The memory interface on its own, over the test database and the scripted model."""
    return build_memories(agent_sessions, scripted_model, hashing_embedder, model_sleep)


@pytest.fixture
def agent_service(
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    fake_store: FakeStore,
    model_sleep: RecordingSleep,
    hashing_embedder: HashingEmbedder,
) -> AgentService:
    """The service without the API, for what no route triggers, such as the idle sweep."""
    return build_agent_service(
        agent_sessions, scripted_model, fake_store.transport, model_sleep, hashing_embedder
    )


@pytest.fixture
def agent_client_factory(
    agent_settings: AgentSettings,
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    model_sleep: RecordingSleep,
    hashing_embedder: HashingEmbedder,
) -> Iterator[AgentClientFactory]:
    """Builds agent API clients over a chosen store transport, closed after the test."""
    with ExitStack() as stack:

        def build(
            store_transport: httpx2.BaseTransport,
            *,
            raise_server_exceptions: bool = True,
            embedder: EmbeddingClient | None = None,
            enable_eval_modes: bool = True,
        ) -> TestClient:
            from agent.api import create_app

            service = build_agent_service(
                agent_sessions,
                scripted_model,
                store_transport,
                model_sleep,
                embedder if embedder is not None else hashing_embedder,
                enable_eval_modes=enable_eval_modes,
            )
            app = create_app(agent_settings, service=service)
            client = TestClient(
                app, base_url=AGENT_BASE_URL, raise_server_exceptions=raise_server_exceptions
            )
            return stack.enter_context(client)

        yield build


@pytest.fixture
def agent_client(agent_client_factory: AgentClientFactory, fake_store: FakeStore) -> TestClient:
    return agent_client_factory(fake_store.transport)
