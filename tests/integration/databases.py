"""Helpers for the throwaway test databases, shared by the store and agent fixtures.

Both test databases live on the same Postgres server as the real ones, so every helper
refuses a database whose name does not contain "test".
"""

import re
from pathlib import Path

import pytest
from alembic.config import Config
from psycopg.errors import DuplicateDatabase, UniqueViolation
from sqlalchemy import Connection, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

UNREACHABLE_MESSAGE = "Postgres not reachable; run docker compose up -d db"

# The database name is interpolated into CREATE DATABASE, so only plain identifiers are
# accepted. Requiring "test" in the name stops a mistyped test database URL from dropping
# the schema of a real database.
_SAFE_DATABASE_NAME = re.compile(r"[a-z_][a-z0-9_]*")


def safe_test_database_name(url: str) -> str:
    name = make_url(url).database
    if name is None or not _SAFE_DATABASE_NAME.fullmatch(name) or "test" not in name:
        pytest.exit(f"Refusing to use database {name!r}: its name must contain 'test'.")
    return name


def create_database(connection: Connection, name: str) -> None:
    try:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    except (ProgrammingError, IntegrityError) as error:
        # This runs before the advisory lock is taken, so two runs started together on a
        # fresh server can both try to create the database. Whichever loses finds it made.
        # Postgres reports the loser as a duplicate database or, if both got past its own
        # check, as a duplicate key in its catalogue.
        if not isinstance(error.orig, (DuplicateDatabase, UniqueViolation)):
            raise


def ensure_database_exists(url: str) -> None:
    name = safe_test_database_name(url)
    maintenance_url = make_url(url).set(database="postgres")
    engine = create_engine(
        maintenance_url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5}
    )
    try:
        with engine.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            ).scalar()
            if exists is None:
                create_database(connection, name)
            # Postgres lets every role connect to a new database. Revoking on every run,
            # not only after creating, also closes a database made before this rule; a
            # second REVOKE is a no-op. The name passed safe_test_database_name above.
            connection.execute(text(f'REVOKE CONNECT ON DATABASE "{name}" FROM PUBLIC'))
    except OperationalError:
        pytest.exit(UNREACHABLE_MESSAGE)
    finally:
        engine.dispose()


def make_alembic_config(ini_path: Path, database_url: str) -> Config:
    config = Config(str(ini_path))
    # configparser treats % as interpolation, so a password containing % must be escaped.
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config
