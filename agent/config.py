"""Agent settings, read once from the environment.

A frozen dataclass rather than pydantic-settings, as in the store: four values do not
justify a dependency, and tests build `AgentSettings` directly instead of patching the
environment.
"""

import os
from dataclasses import dataclass, field

# Local development defaults for commands run on the host; docker-compose sets both for the
# container. The database URL connects as the least-privilege `agent` role, which owns the
# agent database and cannot reach the store's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://agent:agent@localhost:5432/agent"
DEFAULT_BACKEND_URL = "http://localhost:8000"


class ConfigError(Exception):
    """A required setting is missing, so the agent must not start."""


@dataclass(frozen=True)
class AgentSettings:
    database_url: str
    backend_url: str
    # Empty when unset. The model name is never defaulted in code: it comes from AGENT_MODEL,
    # and the service refuses to start without it.
    agent_model: str
    # Excluded from repr so the key cannot reach a log line or traceback that prints settings.
    openai_api_key: str = field(default="", repr=False)


def load_settings() -> AgentSettings:
    # Missing model or key is not an error here: commands that never call the model (such
    # as migrations) still load settings. Whatever builds the model client checks them.
    return AgentSettings(
        database_url=os.environ.get("AGENT_DATABASE_URL", DEFAULT_DATABASE_URL),
        backend_url=os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
    )
