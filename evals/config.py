"""Eval settings, read once from the environment.

A frozen dataclass like the agent's settings. Model names are never defaulted in code:
they come from AGENT_MODEL and JUDGE_MODEL, and whatever needs one checks it is set.
"""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# Local defaults for runs from the host, matching the ports docker compose publishes.
DEFAULT_AGENT_API_URL = "http://127.0.0.1:8001"
DEFAULT_BACKEND_URL = "http://localhost:8000"


@dataclass(frozen=True)
class EvalSettings:
    agent_api_url: str
    backend_url: str
    # The agent model is read only to price the agent's calls and to label results; the
    # agent service itself decides which model it uses.
    agent_model: str
    judge_model: str
    # Excluded from repr so the key cannot reach a log line or traceback that prints settings.
    openai_api_key: str = field(default="", repr=False)
    # None means the SDK's default, the OpenAI API; a URL points the client at another
    # server that speaks the same API, such as Ollama.
    openai_base_url: str | None = None
    # None sends no reasoning setting, so OpenAI calls are unchanged. Not validated here:
    # the dry run must still print its estimate; make_judge_model checks it before a run.
    reasoning_effort: str | None = None
    # The bearer token the store's data routes need (feature 12). Excluded from repr like
    # the key: it lets anyone who holds it write to the store.
    store_service_token: str = field(default="", repr=False)


def load_settings() -> EvalSettings:
    return EvalSettings(
        agent_api_url=os.environ.get("AGENT_API_URL", DEFAULT_AGENT_API_URL).strip(),
        backend_url=os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL).strip(),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        judge_model=os.environ.get("JUDGE_MODEL", "").strip(),
        openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
        openai_base_url=_optional("OPENAI_BASE_URL"),
        reasoning_effort=_optional("MODEL_REASONING_EFFORT"),
        store_service_token=_optional("STORE_SERVICE_TOKEN") or _dev_store_service_token(),
    )


def _dev_store_service_token() -> str:
    """The fixed development token docker compose gives the store when STORE_SERVICE_TOKEN
    is unset. Read from the agent's settings, never copied here, so the two cannot drift;
    imported only when needed, as the agent's other settings are not the runner's concern.
    A production store refuses this value, so falling back to it can only reach a dev one.
    """
    from agent.config import DEV_STORE_SERVICE_TOKEN

    return DEV_STORE_SERVICE_TOKEN


def _optional(name: str) -> str | None:
    """The stripped value, or None when the variable is unset, empty or blank."""
    return os.environ.get(name, "").strip() or None


def display_url(url: str) -> str:
    """Scheme, host and port only, for printing and run.json.

    A URL may carry a user name and password (http://user:secret@host) or a token in its
    path or query; none of that may reach the terminal or a results file.
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return "<unreadable URL>"
    if not parts.scheme or not host:
        return "<unreadable URL>"
    shown = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{shown}" + (f":{port}" if port is not None else "")
