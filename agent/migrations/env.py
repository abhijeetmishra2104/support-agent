"""Alembic environment for the agent database."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

# The memories table's model lives with the memory code; importing it adds the table to
# Base.metadata.
import agent.memory.models  # noqa: F401
from agent.config import load_settings
from agent.db import utc_session_connect_args
from agent.models import Base

config = context.config

if config.config_file_name is not None:
    # Keep loggers that already exist (the app's, pytest's) when migrations run in-process.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def database_url() -> str:
    # A caller-supplied URL (tests, scripts) wins over the environment.
    return config.get_main_option("sqlalchemy.url") or load_settings().database_url


def run_migrations_offline() -> None:
    context.configure(
        url=database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = database_url()
    # Same UTC session as the app, so a migration that reads or backfills timestamps sees
    # them exactly as the service will.
    engine = create_engine(
        url,
        poolclass=pool.NullPool,
        hide_parameters=True,
        connect_args=utc_session_connect_args(url),
    )
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
