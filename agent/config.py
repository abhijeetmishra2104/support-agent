"""Agent settings, read once from the environment.

A frozen dataclass rather than pydantic-settings, as in the store: six values do not
justify a dependency, and tests build `AgentSettings` directly instead of patching the
environment.
"""

import os
import re
from dataclasses import dataclass, field

# Local development defaults for commands run on the host; docker-compose sets both for the
# container. The database URL connects as the least-privilege `agent` role, which owns the
# agent database and cannot reach the store's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://agent:agent@localhost:5432/agent"
DEFAULT_BACKEND_URL = "http://localhost:8000"
# Any single lower-case word: the API names the allowed values, and they differ between
# OpenAI and local servers, so only the shape is checked here. That still stops a stray
# value (two words, a newline) from reaching every request.
_REASONING_EFFORT = re.compile(r"[a-z]+")


class ConfigError(Exception):
    """A required setting is missing or invalid, so the agent must not start."""


@dataclass(frozen=True)
class AgentSettings:
    database_url: str
    backend_url: str
    # Empty when unset. The model name is never defaulted in code: it comes from AGENT_MODEL,
    # and the service refuses to start without it.
    agent_model: str
    # Excluded from repr so the key cannot reach a log line or traceback that prints settings.
    openai_api_key: str = field(default="", repr=False)
    # Both optional, for running the models locally (for example through Ollama). None
    # leaves the OpenAI API and its default reasoning setting exactly as before.
    openai_base_url: str | None = None
    reasoning_effort: str | None = None


def load_settings() -> AgentSettings:
    # Missing model or key is not an error here: commands that never call the model (such
    # as migrations) still load settings. Whatever builds the model client checks them.
    return AgentSettings(
        database_url=os.environ.get("AGENT_DATABASE_URL", DEFAULT_DATABASE_URL),
        backend_url=os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
        openai_base_url=_optional("OPENAI_BASE_URL"),
        reasoning_effort=_reasoning_effort(),
    )


def _optional(name: str) -> str | None:
    """The variable's value, stripped; None when unset or empty. Compose passes an unset
    variable as an empty string, which must mean "not set", not an empty URL."""
    value = os.environ.get(name, "").strip()
    return value or None


def _reasoning_effort() -> str | None:
    effort = _optional("MODEL_REASONING_EFFORT")
    if effort is not None and not _REASONING_EFFORT.fullmatch(effort):
        raise ConfigError(
            "MODEL_REASONING_EFFORT must be one lower-case word, such as none, low or high."
        )
    return effort
