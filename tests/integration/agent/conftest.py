"""Agent integration fixtures: a real `agent_test` database migrated by Alembic, and an
agent API wired to a scripted model and a fake store.

The schema is rebuilt once per session from the agent's migrations, never with
`create_all`, so these tests also prove the migrations are complete. Every test starts from
empty tables. The store fixtures in the parent conftest still apply, and their advisory
lock also serialises runs on this database.

Agent modules that this feature adds are imported inside the fixtures: a conftest that
fails to import would stop the whole run, not just the agent tests.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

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
    RecordingSleep,
    ScriptedModel,
    StepClock,
    default_store,
    store_client,
)
from tests.integration.databases import ensure_database_exists, make_alembic_config

if TYPE_CHECKING:
    from agent.service import AgentService

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ALEMBIC_INI = REPO_ROOT / "agent" / "alembic.ini"
DEFAULT_AGENT_TEST_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/agent_test"
AGENT_TABLES: tuple[str, ...] = ("conversations", "messages", "model_calls", "conversation_tickets")
# conversation_tickets references conversations, so CASCADE empties it and restarts its ids
# along with the tables named here.
TRUNCATED_TABLES: tuple[str, ...] = ("conversations", "messages", "model_calls")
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
        connection.execute(text(f"TRUNCATE {', '.join(TRUNCATED_TABLES)} RESTART IDENTITY CASCADE"))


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
    return AgentSettings(
        database_url=agent_test_db_url,
        backend_url=STORE_BASE_URL,
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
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


class AgentClientFactory(Protocol):
    def __call__(
        self, store_transport: httpx2.BaseTransport, *, raise_server_exceptions: bool = True
    ) -> TestClient: ...


def build_agent_service(
    sessions: sessionmaker[Session],
    model: ScriptedModel,
    store_transport: httpx2.BaseTransport,
    sleep: RecordingSleep,
) -> AgentService:
    from agent.service import AgentService

    return AgentService(
        sessions=sessions,
        model=model,
        store=store_client(store_transport),
        sleep=sleep,
        clock=StepClock(),
        today=lambda: TODAY,
    )


@pytest.fixture
def agent_client_factory(
    agent_settings: AgentSettings,
    agent_sessions: sessionmaker[Session],
    scripted_model: ScriptedModel,
    model_sleep: RecordingSleep,
) -> Iterator[AgentClientFactory]:
    """Builds agent API clients over a chosen store transport, closed after the test."""
    with ExitStack() as stack:

        def build(
            store_transport: httpx2.BaseTransport, *, raise_server_exceptions: bool = True
        ) -> TestClient:
            from agent.api import create_app

            service = build_agent_service(
                agent_sessions, scripted_model, store_transport, model_sleep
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
