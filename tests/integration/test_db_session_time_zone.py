"""The store's engine reads timestamps in UTC whatever the server's default time zone is.

Fixture timestamps are checked to fall within years 1 to 9999 in UTC. psycopg turns a
`timestamptz` into the session's time zone on read, so under a session zone east of UTC
the latest valid instant, `9999-12-31T23:59:59Z`, lands in year 10000 and cannot be read
back. The engine must therefore pin every connection to UTC rather than inherit the
server's or the database's default.

These tests give the test database a non-UTC default for their duration only. The suite
holds an advisory lock, so no other run is connected to the database meanwhile.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from backend.config import Settings
from backend.db import make_engine
from backend.main import create_app
from tests.conftest import STORE_TEST_SERVICE_TOKEN, STORE_TEST_URL, store_auth_headers
from tests.integration.factories import FixtureBuilder, load, parse_time

# East of UTC, so the latest valid UTC instant falls in year 10000 when read in this zone.
NON_UTC_ZONE = "Asia/Kolkata"
LATEST_VALID_INSTANT = "9999-12-31T23:59:59Z"
CUSTOMER_ID = 1


def _admin_engine(database_url: str) -> Engine:
    # ALTER DATABASE cannot run inside a transaction block.
    return create_engine(
        database_url,
        poolclass=NullPool,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 5},
    )


def _database_name(database_url: str) -> str:
    name = make_url(database_url).database
    assert name is not None
    # The conftest already restricts the name to a plain lower-case identifier.
    return name


def _show_time_zone(engine: Engine) -> str:
    with engine.connect() as connection:
        zone = connection.execute(text("SHOW TimeZone")).scalar_one()
    assert isinstance(zone, str)
    return zone


@pytest.fixture
def non_utc_database_default(
    test_db_url: str, migrated_engine: Engine, exclusive_test_run: None
) -> Iterator[None]:
    """Make new sessions on the test database default to a zone other than UTC."""
    name = _database_name(test_db_url)
    admin = _admin_engine(test_db_url)
    try:
        with admin.connect() as connection:
            connection.execute(text(f"ALTER DATABASE \"{name}\" SET TimeZone = '{NON_UTC_ZONE}'"))
        yield
    finally:
        try:
            with admin.connect() as connection:
                connection.execute(text(f'ALTER DATABASE "{name}" RESET TimeZone'))
        finally:
            admin.dispose()
            # Drop any pooled session opened under the non-UTC default so later tests
            # only ever see sessions started after the reset.
            migrated_engine.dispose()


@pytest.fixture
def store_engine(test_db_url: str, non_utc_database_default: None) -> Iterator[Engine]:
    engine = make_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def store_client(test_db_url: str, non_utc_database_default: None) -> Iterator[TestClient]:
    app = create_app(
        Settings(
            database_url=test_db_url,
            enable_admin_routes=True,
            service_token=STORE_TEST_SERVICE_TOKEN,
        )
    )
    try:
        with TestClient(app, base_url=STORE_TEST_URL, headers=store_auth_headers()) as test_client:
            yield test_client
    finally:
        engine = getattr(app.state, "engine", None)
        if isinstance(engine, Engine):
            engine.dispose()


def test_database_default_time_zone_is_not_utc_during_these_tests(
    test_db_url: str, non_utc_database_default: None
) -> None:
    # Guards the setup: without a non-UTC default the tests below would prove nothing.
    plain = _admin_engine(test_db_url)
    try:
        assert _show_time_zone(plain) == NON_UTC_ZONE
    finally:
        plain.dispose()


def test_store_engine_sessions_use_utc_when_the_database_default_is_not_utc(
    store_engine: Engine,
) -> None:
    # Postgres names the same zone either way; the server's own default is spelled Etc/UTC.
    assert _show_time_zone(store_engine) in {"UTC", "Etc/UTC"}


def test_latest_valid_instant_reads_back_when_the_database_default_is_not_utc(
    store_client: TestClient,
) -> None:
    data = FixtureBuilder().customer(CUSTOMER_ID).build()
    data["customers"][0]["created_at"] = LATEST_VALID_INSTANT
    load(store_client, data)

    response = store_client.get(f"/customers/{CUSTOMER_ID}")

    assert response.status_code == 200, response.text
    assert parse_time(response.json()["created_at"]) == datetime(
        9999, 12, 31, 23, 59, 59, tzinfo=UTC
    )
