"""Store settings, read once from the environment.

A frozen dataclass rather than pydantic-settings: three values do not justify a dependency,
and tests build `Settings` directly instead of patching the environment.
"""

import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

# Local development default for commands run on the host; docker-compose sets
# STORE_DATABASE_URL for the container. Both connect as the least-privilege `store` role,
# which owns the store database and cannot reach the agent's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://store:store@localhost:5432/store"

# The host part of a web origin after lower-casing: a name or a bracketed IPv6 address and
# an optional port. Anything else (userinfo, a wildcard, spaces, an empty port) is refused.
_ORIGIN_NETLOC = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(:[0-9]{1,5})?")
# A browser leaves the scheme's default port out of the Origin header.
_DEFAULT_PORTS = {"http": 80, "https": 443}

WEB_ORIGIN_RULE = (
    "WEB_ORIGIN must be one exact origin: http or https, a host, an optional port, and "
    "nothing else (for example http://localhost:5173)."
)


class ConfigError(Exception):
    """A setting the store refuses to start with."""


@dataclass(frozen=True)
class Settings:
    database_url: str
    enable_admin_routes: bool
    # Defaulted so settings built without it (most tests) mean "no CORS at all".
    web_origin: str | None = None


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


def load_settings() -> Settings:
    # Only the exact string "true" enables the admin routes, so a typo such as "True" or
    # "1" fails closed instead of exposing reset and load.
    return Settings(
        database_url=os.environ.get("STORE_DATABASE_URL", DEFAULT_DATABASE_URL),
        enable_admin_routes=os.environ.get("ENABLE_ADMIN_ROUTES") == "true",
        web_origin=check_web_origin(os.environ.get("WEB_ORIGIN")),
    )
