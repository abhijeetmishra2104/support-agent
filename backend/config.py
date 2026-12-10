"""Store settings, read once from the environment.

A frozen dataclass rather than pydantic-settings: two values do not justify a dependency,
and tests build `Settings` directly instead of patching the environment.
"""

import os
from dataclasses import dataclass

# Local development default for commands run on the host; docker-compose sets
# STORE_DATABASE_URL for the container. Both connect as the least-privilege `store` role,
# which owns the store database and cannot reach the agent's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://store:store@localhost:5432/store"


@dataclass(frozen=True)
class Settings:
    database_url: str
    enable_admin_routes: bool


def load_settings() -> Settings:
    # Only the exact string "true" enables the admin routes, so a typo such as "True" or
    # "1" fails closed instead of exposing reset and load.
    return Settings(
        database_url=os.environ.get("STORE_DATABASE_URL", DEFAULT_DATABASE_URL),
        enable_admin_routes=os.environ.get("ENABLE_ADMIN_ROUTES") == "true",
    )
