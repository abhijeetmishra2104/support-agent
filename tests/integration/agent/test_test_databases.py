"""The throwaway test databases are closed to every role that does not own them, like the
real ones: Postgres grants CONNECT to PUBLIC on every new database unless it is revoked.

This lives with the agent tests because only here are both test database URLs in scope.
"""

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from tests.integration.databases import ensure_database_exists


def _public_can_connect(url: str) -> bool:
    name = make_url(url).database
    engine = create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 5})
    try:
        with engine.connect() as connection:
            allowed: bool = connection.execute(
                text("SELECT has_database_privilege('public', :name, 'CONNECT')"),
                {"name": name},
            ).scalar_one()
    finally:
        engine.dispose()
    return allowed


@pytest.mark.parametrize("url_fixture", ["test_db_url", "agent_test_db_url"])
def test_public_cannot_connect_to_the_test_databases(
    url_fixture: str, request: pytest.FixtureRequest
) -> None:
    url: str = request.getfixturevalue(url_fixture)

    assert _public_can_connect(url) is False


@pytest.mark.parametrize("url_fixture", ["test_db_url", "agent_test_db_url"])
def test_ensuring_an_existing_test_database_again_keeps_it_closed(
    url_fixture: str, request: pytest.FixtureRequest
) -> None:
    url: str = request.getfixturevalue(url_fixture)

    ensure_database_exists(url)
    ensure_database_exists(url)

    assert _public_can_connect(url) is False


def test_a_newly_created_test_database_is_closed_to_public(test_db_url: str) -> None:
    name = f"revoke_probe_test_{os.getpid()}"
    url = make_url(test_db_url).set(database=name).render_as_string(hide_password=False)
    maintenance = create_engine(
        make_url(test_db_url).set(database="postgres"),
        poolclass=NullPool,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 5},
    )
    try:
        ensure_database_exists(url)

        assert _public_can_connect(url) is False
    finally:
        with maintenance.connect() as connection:
            # The name is built above from a fixed prefix and a process id, never input.
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        maintenance.dispose()
