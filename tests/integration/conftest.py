"""Integration fixtures: a real Postgres `store_test` database whose schema comes from Alembic.

The schema is rebuilt once per session by dropping `public` and running the migrations,
never with `create_all`, so these tests also prove the migrations are complete. Every
test then starts from empty tables.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from backend.config import Settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL
from tests.integration.databases import (
    ensure_database_exists,
    make_alembic_config,
    safe_test_database_name,
)
from tests.integration.factories import STORE_TABLES

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "backend" / "alembic.ini"
DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/store_test"
# Any fixed number works; every test run must use the same one so runs queue on it.
TEST_RUN_LOCK_KEY = 4_201_001


@pytest.fixture(scope="session")
def test_db_url() -> str:
    url = os.environ.get("TEST_STORE_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)
    ensure_database_exists(url)
    return url


@pytest.fixture
def alembic_config(test_db_url: str) -> Config:
    return make_alembic_config(ALEMBIC_INI, test_db_url)


@pytest.fixture(scope="session")
def exclusive_test_run(test_db_url: str) -> Iterator[None]:
    """Hold a Postgres advisory lock for the whole session.

    Every run drops and truncates the same `store_test` database. Without this lock a
    second run started while the first is going would wipe the first run's data midway;
    with it the second run waits until the first finishes.
    """
    lock_engine = create_engine(
        test_db_url,
        poolclass=NullPool,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 5},
    )
    # A dedicated connection: a session-level advisory lock lives as long as the
    # connection that took it, and AUTOCOMMIT keeps it from sitting idle in a transaction.
    with lock_engine.connect() as connection:
        connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": TEST_RUN_LOCK_KEY})
        try:
            yield
        finally:
            connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": TEST_RUN_LOCK_KEY})
    lock_engine.dispose()


def _reset_database_time_zone(url: str) -> None:
    # A run killed while a test had changed the database's default time zone would leave
    # that default behind; clearing it means every run starts from the server's default.
    name = safe_test_database_name(url)
    engine = create_engine(
        url, poolclass=NullPool, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5}
    )
    try:
        with engine.connect() as connection:
            connection.execute(text(f'ALTER DATABASE "{name}" RESET TimeZone'))
    finally:
        engine.dispose()


@pytest.fixture(scope="session")
def migrated_engine(test_db_url: str, exclusive_test_run: None) -> Iterator[Engine]:
    _reset_database_time_zone(test_db_url)
    engine = create_engine(test_db_url, connect_args={"connect_timeout": 5})
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    command.upgrade(make_alembic_config(ALEMBIC_INI, test_db_url), "head")
    yield engine
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_db(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        # A leaked open transaction would make TRUNCATE wait forever; fail fast instead.
        connection.execute(text("SET LOCAL lock_timeout = '5s'"))
        # Only tables the migrations made. Tests can name a table before its migration
        # exists; truncating it here would stop every integration test, not only the
        # tests about that table. test_migrations checks every table is created.
        existing = set(
            connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            ).scalars()
        )
        tables = [table for table in STORE_TABLES if table in existing]
        connection.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))


@pytest.fixture
def session_factory(migrated_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=migrated_engine, expire_on_commit=False)


def _dispose_app_engine(app: FastAPI) -> None:
    # Each test builds its own app and engine. Disposing it stops pooled connections from
    # piling up across hundreds of tests and exhausting Postgres's connection limit.
    engine = getattr(app.state, "engine", None)
    if isinstance(engine, Engine):
        engine.dispose()


def _client_for(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings)
    with TestClient(app, base_url=STORE_TEST_URL) as test_client:
        yield test_client
    _dispose_app_engine(app)


@pytest.fixture
def client(test_db_url: str) -> Iterator[TestClient]:
    yield from _client_for(Settings(database_url=test_db_url, enable_admin_routes=True))


@pytest.fixture
def client_admin_disabled(test_db_url: str) -> Iterator[TestClient]:
    yield from _client_for(Settings(database_url=test_db_url, enable_admin_routes=False))
