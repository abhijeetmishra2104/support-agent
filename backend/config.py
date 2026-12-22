"""Store settings, read once from the environment.

A frozen dataclass rather than pydantic-settings: a handful of values do not justify a
dependency, and tests build `Settings` directly instead of patching the environment.
"""

import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# Local development default for commands run on the host; docker-compose sets
# STORE_DATABASE_URL for the container. Both connect as the least-privilege `store` role,
# which owns the store database and cannot reach the agent's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://store:store@localhost:5432/store"

# The service token outside production when STORE_SERVICE_TOKEN is unset. The same string
# is the agent's development default and docker-compose.yml's, so a local stack works
# without setting anything; production refuses it.
DEV_STORE_SERVICE_TOKEN = "dev-store-service-token-not-for-production-0001"  # gitleaks:allow
# 256 bits: the least a shared secret may have, in any environment.
MIN_SECRET_BYTES = 32

# The host part of a web origin after lower-casing: a name or a bracketed IPv6 address and
# an optional port. Anything else (userinfo, a wildcard, spaces, an empty port) is refused.
_ORIGIN_NETLOC = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(:[0-9]{1,5})?")
# A browser leaves the scheme's default port out of the Origin header.
_DEFAULT_PORTS = {"http": 80, "https": 443}
# One DNS name (labels of letters, digits and inner hyphens) or an IPv4 address, which has
# the same shape. No wildcard, port, scheme, path or IPv6 bracket can match.
_HOST_NAME = re.compile(
    r"(?=.{1,253}$)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*"
)
MAX_ALLOWED_HOSTS = 20

WEB_ORIGIN_RULE = (
    "WEB_ORIGIN must be one exact origin: http or https, a host, an optional port, and "
    "nothing else (for example http://localhost:5173)."
)
ENVIRONMENT_RULE = (
    'ENVIRONMENT must be "production", "development" or unset (which means development).'
)
SERVICE_TOKEN_MISSING = (
    "STORE_SERVICE_TOKEN must be set in production: the token the agent sends on every "
    "store call (generate one with `openssl rand -hex 32`)."
)
SERVICE_TOKEN_TOO_SHORT = f"STORE_SERVICE_TOKEN must be at least {MIN_SECRET_BYTES} bytes long."
SERVICE_TOKEN_IS_DEV_VALUE = (
    "STORE_SERVICE_TOKEN must not be the development token in production; set a random one."
)
ADMIN_ROUTES_IN_PRODUCTION = (
    "ENABLE_ADMIN_ROUTES must not be true in production: the admin routes load, reset and "
    "fail the store's data without the service token. Leave it unset or false."
)
ALLOWED_HOSTS_RULE = (
    "ALLOWED_HOSTS must be a comma-separated list of at most 20 host names or IPv4 "
    "addresses, such as chat.example.com, with no wildcard, port or scheme."
)


class ConfigError(Exception):
    """A setting the store refuses to start with."""


@dataclass(frozen=True)
class Settings:
    database_url: str
    enable_admin_routes: bool
    # Defaulted so settings built without it (most tests) mean "no CORS at all".
    web_origin: str | None = None
    # Host names added to the Host check's defaults, such as a deployed demo's domain.
    allowed_hosts: tuple[str, ...] = ()
    # The bearer token the agent sends; never in a repr, so a logged Settings cannot leak it.
    service_token: str = field(default=DEV_STORE_SERVICE_TOKEN, repr=False)
    production: bool = False


def check_web_origin(value: str | None) -> str | None:
    """WEB_ORIGIN as CORS should compare it: None when unset or blank, otherwise
    `scheme://host[:port]` with the host lower-cased, one trailing slash dropped, the port
    written as a browser writes it and the scheme's default port left out.

    The agent has its own copy with the same rules: it may not import the backend.
    Raises ConfigError for anything but one exact http or https origin, so a wildcard, a
    list, a path, a query, a fragment or userinfo stops the store from starting. The error
    never repeats the value, which may hold credentials.
    """
    origin = (value or "").strip() or None
    if origin is None:
        return None
    normalised = _normalise_origin(origin)
    if normalised is None:
        raise ConfigError(WEB_ORIGIN_RULE)
    return normalised


def _normalise_origin(origin: str) -> str | None:
    # urlsplit drops an empty query or fragment, so their markers are checked on the raw text.
    if "?" in origin or "#" in origin:
        return None
    try:
        parts = urlsplit(origin)
        # Reading the port raises ValueError when it is above 65535 or not a number.
        port = parts.port
    except ValueError:
        return None
    match = _ORIGIN_NETLOC.fullmatch(parts.netloc.lower())
    if (
        match is None
        or port == 0
        or parts.scheme not in _DEFAULT_PORTS
        or parts.path not in ("", "/")
    ):
        return None
    # The host as written (brackets kept around IPv6); the port through int(), so :05173
    # becomes :5173 as the browser sends it.
    base = f"{parts.scheme}://{match.group(1)}"
    if port is None or port == _DEFAULT_PORTS[parts.scheme]:
        return base
    return f"{base}:{port}"


def check_allowed_hosts(value: str | None) -> tuple[str, ...]:
    """ALLOWED_HOSTS as the Host check should add them: lower-cased names, () when unset
    or blank.

    The agent has its own copy with the same rules: it may not import the backend.
    Raises ConfigError unless the value is a comma-separated list of at most 20 DNS names
    or IPv4 addresses: a wildcard would undo the Host check, and a port, scheme or path is
    not a host. The error never repeats the value.
    """
    text = (value or "").strip()
    if not text:
        return ()
    hosts = tuple(name.strip().lower() for name in text.split(","))
    if len(hosts) > MAX_ALLOWED_HOSTS or not all(_HOST_NAME.fullmatch(h) for h in hosts):
        raise ConfigError(ALLOWED_HOSTS_RULE)
    return hosts


def check_environment(value: str | None) -> bool:
    """True for production, False for development (unset, empty or "development").

    Any other value raises ConfigError, so a typo such as "prod" cannot quietly switch
    the production rules off. The error never repeats the value.
    """
    if value in (None, "", "development"):
        return False
    if value == "production":
        return True
    raise ConfigError(ENVIRONMENT_RULE)


def check_service_token(value: str | None, *, production: bool) -> str:
    """The token every non-public store route requires.

    Unset or blank falls back to DEV_STORE_SERVICE_TOKEN outside production and is refused
    in production, as is the development token itself. A value under MIN_SECRET_BYTES is
    refused everywhere. A set value is used exactly as given (not trimmed), so the agent,
    reading the same variable, sends the same bytes. Errors never repeat the value.
    """
    if value is None or not value.strip():
        if production:
            raise ConfigError(SERVICE_TOKEN_MISSING)
        return DEV_STORE_SERVICE_TOKEN
    if len(value.encode()) < MIN_SECRET_BYTES:
        raise ConfigError(SERVICE_TOKEN_TOO_SHORT)
    if production and value == DEV_STORE_SERVICE_TOKEN:
        raise ConfigError(SERVICE_TOKEN_IS_DEV_VALUE)
    return value


def check_admin_routes(*, enabled: bool, production: bool) -> None:
    """Refuse admin routes in production with ConfigError.

    They exist for local use and evals, and are open without the service token, so a
    production store that served them could be emptied by anyone who reaches it. Checked
    both when the settings are read and when the app is built, so settings made in code
    cannot slip past it.
    """
    if enabled and production:
        raise ConfigError(ADMIN_ROUTES_IN_PRODUCTION)


def load_settings() -> Settings:
    production = check_environment(os.environ.get("ENVIRONMENT"))
    # Only the exact string "true" enables the admin routes, so a typo such as "True" or
    # "1" fails closed instead of exposing reset and load.
    enable_admin_routes = os.environ.get("ENABLE_ADMIN_ROUTES") == "true"
    check_admin_routes(enabled=enable_admin_routes, production=production)
    return Settings(
        database_url=os.environ.get("STORE_DATABASE_URL", DEFAULT_DATABASE_URL),
        enable_admin_routes=enable_admin_routes,
        web_origin=check_web_origin(os.environ.get("WEB_ORIGIN")),
        allowed_hosts=check_allowed_hosts(os.environ.get("ALLOWED_HOSTS")),
        service_token=check_service_token(
            os.environ.get("STORE_SERVICE_TOKEN"), production=production
        ),
        production=production,
    )
