"""Agent settings, read once from the environment.

A frozen dataclass rather than pydantic-settings, as in the store: a dozen values do not
justify a dependency, and tests build `AgentSettings` directly instead of patching the
environment.
"""

import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# Local development defaults for commands run on the host; docker-compose sets both for the
# container. The database URL connects as the least-privilege `agent` role, which owns the
# agent database and cannot reach the store's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://agent:agent@localhost:5432/agent"
DEFAULT_BACKEND_URL = "http://localhost:8000"
# Any single lower-case word: the API names the allowed values, and they differ between
# OpenAI and local servers, so only the shape is checked here. That still stops a stray
# value (two words, a newline) from reaching every request.
_REASONING_EFFORT = re.compile(r"[a-z]+")
# Plain http is accepted only to this machine or, from a container, to the Docker host,
# where Ollama runs. Anywhere else the API key and every conversation would cross the
# network unencrypted, so a remote URL must be https.
_PLAIN_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
# The host part of a web origin after lower-casing: a name or a bracketed IPv6 address and
# an optional port. Anything else (userinfo, spaces, an empty port) is refused.
_ORIGIN_NETLOC = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(:[0-9]{1,5})?")
_DEFAULT_PORTS = {"http": 80, "https": 443}
# Plain dollars, optionally with a fraction: no sign, exponent, currency sign or grouping,
# so "1,50" or "$1" stops the agent instead of being read as something else.
_DOLLARS = re.compile(r"[0-9]{1,9}(\.[0-9]{1,9})?")
# A whole number with no sign; the range is checked after.
_WHOLE_NUMBER = re.compile(r"[0-9]{1,5}")
MAX_RATE_LIMIT = 10_000
# The model's context size in tokens. 4096 matches OLLAMA_CONTEXT_LENGTH, the size the
# local model runs with on the Mac and on Modal (and the eval baseline was made at). 0
# turns request trimming off, for models with large contexts such as OpenAI's. Below 1024
# the prompt and tools alone would not fit; the top only keeps out absurd values.
DEFAULT_MODEL_CONTEXT_TOKENS = 4096
MIN_MODEL_CONTEXT_TOKENS = 1024
MAX_MODEL_CONTEXT_TOKENS = 10_000_000
_TOKEN_COUNT = re.compile(r"[0-9]{1,8}")
# One DNS name (labels of letters, digits and inner hyphens) or an IPv4 address, which has
# the same shape. No wildcard, port, scheme, path or IPv6 bracket can match.
_HOST_NAME = re.compile(
    r"(?=.{1,253}$)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*"
)
MAX_ALLOWED_HOSTS = 20
# The secrets outside production when SESSION_SECRET or STORE_SERVICE_TOKEN is unset.
# docker-compose.yml uses the same strings, and the store's development token is the same
# as this one, so a local stack works without setting anything; production refuses both.
DEV_SESSION_SECRET = "dev-session-secret-not-for-production-use-0001"  # gitleaks:allow
DEV_STORE_SERVICE_TOKEN = "dev-store-service-token-not-for-production-0001"  # gitleaks:allow
# 256 bits: the least a shared secret may have, in any environment.
MIN_SECRET_BYTES = 32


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
    # Empty when unset, like agent_model: the embedding model for memories comes from
    # EMBEDDING_MODEL and is never defaulted in code.
    embedding_model: str = ""
    # Modes that exist only for the evals: today the full-history conversation, which
    # replays past transcripts. Off unless ENABLE_EVAL_MODES is exactly "true".
    enable_eval_modes: bool = False
    # The one browser origin (the web UI) allowed to call the API through CORS. None turns
    # CORS off entirely, which is the default.
    web_origin: str | None = None
    # The most today's recorded model calls may cost, in USD, before new messages are
    # refused until the next UTC midnight. None (the default) means no limit.
    daily_cost_limit_usd: float | None = None
    # How many messages one client address may post a minute. None (the default) means no
    # limit, which the eval runner needs: it posts every message from one address.
    message_rate_limit_per_minute: int | None = None
    # Host names the API answers to on top of the defaults, such as a deployed demo's own
    # domain. Empty (the default) leaves only localhost, 127.0.0.1 and the service name.
    allowed_hosts: tuple[str, ...] = ()
    # ENVIRONMENT is "production": the secrets below must then be set, long enough and not
    # the development values.
    production: bool = False
    # Signs the session cookies. Excluded from repr, like the API key: anyone holding it
    # could sign in as any customer.
    session_secret: str = field(default=DEV_SESSION_SECRET, repr=False)
    # Sent to the store on every call, so the store's write routes accept only the agent.
    store_service_token: str = field(default=DEV_STORE_SERVICE_TOKEN, repr=False)
    # How many sign-in attempts one client address may make a minute, customer and staff
    # together. None (the default) means no limit; production compose sets one.
    login_rate_limit_per_minute: int | None = None
    # How many tokens one model request may hold, the answer included. Requests that would
    # not fit leave out their oldest turns (agent/context_fit.py); 0 sends them whole.
    model_context_tokens: int = DEFAULT_MODEL_CONTEXT_TOKENS


def load_settings() -> AgentSettings:
    # Missing model or key is not an error here: commands that never call the model (such
    # as migrations) still load settings. Whatever builds the model client checks them.
    production = check_environment(os.environ.get("ENVIRONMENT"))
    return AgentSettings(
        database_url=os.environ.get("AGENT_DATABASE_URL", DEFAULT_DATABASE_URL),
        backend_url=os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
        openai_base_url=check_base_url(os.environ.get("OPENAI_BASE_URL")),
        reasoning_effort=check_reasoning_effort(os.environ.get("MODEL_REASONING_EFFORT")),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "").strip(),
        enable_eval_modes=check_eval_modes(
            os.environ.get("ENABLE_EVAL_MODES"), production=production
        ),
        web_origin=check_web_origin(os.environ.get("WEB_ORIGIN")),
        daily_cost_limit_usd=check_daily_cost_limit(os.environ.get("DAILY_COST_LIMIT_USD")),
        message_rate_limit_per_minute=check_rate_limit(
            os.environ.get("MESSAGE_RATE_LIMIT_PER_MINUTE")
        ),
        allowed_hosts=check_allowed_hosts(os.environ.get("ALLOWED_HOSTS")),
        production=production,
        session_secret=check_secret(
            "SESSION_SECRET",
            os.environ.get("SESSION_SECRET"),
            production=production,
            dev_value=DEV_SESSION_SECRET,
        ),
        store_service_token=check_secret(
            "STORE_SERVICE_TOKEN",
            os.environ.get("STORE_SERVICE_TOKEN"),
            production=production,
            dev_value=DEV_STORE_SERVICE_TOKEN,
        ),
        login_rate_limit_per_minute=check_rate_limit(
            os.environ.get("LOGIN_RATE_LIMIT_PER_MINUTE"), name="LOGIN_RATE_LIMIT_PER_MINUTE"
        ),
        model_context_tokens=check_context_tokens(os.environ.get("MODEL_CONTEXT_TOKENS")),
    )


def check_environment(value: str | None) -> bool:
    """True for production, False for development (unset, empty or "development").

    The store has its own copy with the same rules: the agent may not import the backend.
    Any other value raises ConfigError, so a typo such as "prod" cannot quietly switch the
    production rules off.
    """
    if value in (None, "", "development"):
        return False
    if value == "production":
        return True
    raise ConfigError(
        'ENVIRONMENT must be "production", "development" or unset (which means development).'
    )


def check_eval_modes(value: str | None, *, production: bool) -> bool:
    """True only for the exact string "true", as for the store's ENABLE_ADMIN_ROUTES, so a
    typo such as "True" or "1" leaves the eval modes off.

    Production refuses them: they replay past transcripts or switch memory off, which only
    the evals need. Production compose already sets them off; this holds if it ever does not.
    """
    enabled = value == "true"
    refuse_eval_modes_in_production(enabled=enabled, production=production)
    return enabled


def refuse_eval_modes_in_production(*, enabled: bool, production: bool) -> None:
    """Raise ConfigError when the eval modes are on in production. Shared by load_settings
    and the app factory, so settings built in code cannot skip the check."""
    if enabled and production:
        raise ConfigError("ENABLE_EVAL_MODES must not be true in production.")


def check_secret(name: str, value: str | None, *, production: bool, dev_value: str) -> str:
    """A shared secret such as SESSION_SECRET, as the agent should use it.

    Unset or blank falls back to dev_value outside production and is refused in
    production, as is dev_value itself. A value under MIN_SECRET_BYTES is refused
    everywhere. A set value is used exactly as given (not trimmed), so the agent and the
    store, reading the same variable, agree on the same bytes. Errors name the variable and
    never repeat the value.
    """
    if value is None or not value.strip():
        if production:
            raise ConfigError(
                f"{name} must be set in production (generate one with `openssl rand -hex 32`)."
            )
        return dev_value
    if len(value.encode()) < MIN_SECRET_BYTES:
        raise ConfigError(f"{name} must be at least {MIN_SECRET_BYTES} bytes long.")
    if production and value == dev_value:
        raise ConfigError(f"{name} must not be the development value in production.")
    return value


def check_base_url(value: str | None) -> str | None:
    """OPENAI_BASE_URL as the model client should use it: stripped, None when unset or
    empty (compose passes an unset variable as an empty string).

    Public so every service that reads the variable checks it the same way. Raises
    ConfigError for anything but https, or http to a loopback host or the Docker host. The
    error never repeats the value, which may hold credentials.
    """
    url = (value or "").strip() or None
    if url is not None and not _is_allowed_base_url(url):
        raise ConfigError(
            "OPENAI_BASE_URL must be an https URL, or an http URL to localhost, 127.0.0.1, "
            "::1 or host.docker.internal."
        )
    return url


def _is_allowed_base_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:  # for example an unclosed IPv6 bracket
        return False
    if not host:
        return False
    return parts.scheme == "https" or (parts.scheme == "http" and host in _PLAIN_HTTP_HOSTS)


def check_reasoning_effort(value: str | None) -> str | None:
    """MODEL_REASONING_EFFORT as it should be sent: stripped, None when unset or empty.

    Public so every service that reads the variable checks it the same way. Raises
    ConfigError for anything but one lower-case word.
    """
    effort = (value or "").strip() or None
    if effort is not None and not _REASONING_EFFORT.fullmatch(effort):
        raise ConfigError(
            "MODEL_REASONING_EFFORT must be one lower-case word, such as none, low or high."
        )
    return effort


def check_web_origin(value: str | None) -> str | None:
    """WEB_ORIGIN as CORS should compare it: None when unset or blank, otherwise
    `scheme://host[:port]` with the host lower-cased, one trailing slash dropped, the port
    without leading zeros and left out when it is the scheme's default.

    The store has its own copy with the same rules: the agent may not import the backend.
    Raises ConfigError for anything but one exact http or https origin, so a wildcard, a
    list, a path, a query, a fragment or userinfo stops the agent from starting. The error
    never repeats the value, which may hold credentials.
    """
    origin = (value or "").strip() or None
    if origin is None:
        return None
    normalised = _normalise_origin(origin)
    if normalised is None:
        raise ConfigError(
            "WEB_ORIGIN must be one exact origin, such as http://localhost:5173: http or "
            "https, a host and an optional port, with no path, query or wildcard."
        )
    return normalised


def _normalise_origin(origin: str) -> str | None:
    # urlsplit drops an empty query or fragment, so their markers are checked on the raw text.
    if "?" in origin or "#" in origin:
        return None
    try:
        parts = urlsplit(origin)
        # Reading the port raises ValueError when it is above 65535.
        port_in_range = parts.port != 0
    except ValueError:
        return None
    netloc = _ORIGIN_NETLOC.fullmatch(parts.netloc.lower())
    if (
        netloc is None
        or not port_in_range
        or parts.scheme not in ("http", "https")
        or parts.path not in ("", "/")
    ):
        return None
    host, port = netloc.group(1), netloc.group(2)
    if port is None:
        return f"{parts.scheme}://{host}"
    # The browser's Origin header spells the port without leading zeros and leaves out the
    # scheme's default port, and CORS compares the strings exactly, so the setting must too.
    number = int(port[1:])
    if number == _DEFAULT_PORTS[parts.scheme]:
        return f"{parts.scheme}://{host}"
    return f"{parts.scheme}://{host}:{number}"


def check_daily_cost_limit(value: str | None) -> float | None:
    """DAILY_COST_LIMIT_USD as a number of dollars: None when unset or blank.

    Raises ConfigError for anything but a plain, finite amount of zero or more, such as
    1.50. The error never repeats the value.
    """
    text = (value or "").strip()
    if not text:
        return None
    # The pattern alone keeps out nan, inf, signs and exponents, and its length cap keeps
    # the number finite.
    if not _DOLLARS.fullmatch(text):
        raise ConfigError(
            "DAILY_COST_LIMIT_USD must be an amount in US dollars of zero or more, such as "
            "1.50, or empty for no limit."
        )
    return float(text)


def check_rate_limit(
    value: str | None, *, name: str = "MESSAGE_RATE_LIMIT_PER_MINUTE"
) -> int | None:
    """A per-minute rate limit such as MESSAGE_RATE_LIMIT_PER_MINUTE (named by `name`) as a
    count: None when unset or blank.

    Raises ConfigError for anything but a whole number from 1 to 10,000. The error never
    repeats the value.
    """
    text = (value or "").strip()
    if not text:
        return None
    limit = int(text) if _WHOLE_NUMBER.fullmatch(text) else 0
    if not 1 <= limit <= MAX_RATE_LIMIT:
        raise ConfigError(f"{name} must be a whole number from 1 to 10000, or empty for no limit.")
    return limit


def check_allowed_hosts(value: str | None) -> tuple[str, ...]:
    """ALLOWED_HOSTS as the Host check should add them: lower-cased names, () when unset
    or blank.

    The store has its own copy with the same rules: the agent may not import the backend.
    Raises ConfigError unless the value is a comma-separated list of at most 20 DNS names
    or IPv4 addresses: a wildcard would undo the Host check, and a port, scheme or path is
    not a host. The error never repeats the value.
    """
    text = (value or "").strip()
    if not text:
        return ()
    hosts = tuple(name.strip().lower() for name in text.split(","))
    if len(hosts) > MAX_ALLOWED_HOSTS or not all(_HOST_NAME.fullmatch(h) for h in hosts):
        raise ConfigError(
            "ALLOWED_HOSTS must be a comma-separated list of at most 20 host names or IPv4 "
            "addresses, such as chat.example.com, with no wildcard, port or scheme."
        )
    return hosts


def check_context_tokens(value: str | None) -> int:
    """MODEL_CONTEXT_TOKENS as a token count: 4096 when unset or blank (compose passes an
    unset variable as an empty string), 0 for no trimming.

    Raises ConfigError for anything but 0 or a whole number from 1024 to 10,000,000. The
    error never repeats the value.
    """
    text = (value or "").strip()
    if not text:
        return DEFAULT_MODEL_CONTEXT_TOKENS
    tokens = int(text) if _TOKEN_COUNT.fullmatch(text) else -1
    if tokens != 0 and not MIN_MODEL_CONTEXT_TOKENS <= tokens <= MAX_MODEL_CONTEXT_TOKENS:
        raise ConfigError(
            "MODEL_CONTEXT_TOKENS must be 0 (no trimming) or a whole number from 1024 to "
            "10000000, or empty for 4096."
        )
    return tokens
