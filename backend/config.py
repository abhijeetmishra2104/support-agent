"""Store settings, read once from the environment.

A frozen dataclass rather than pydantic-settings: three values do not justify a dependency,
and tests build `Settings` directly instead of patching the environment.
"""

import os
from dataclasses import dataclass
from urllib.parse import urlsplit

# Local development default for commands run on the host; docker-compose sets
# STORE_DATABASE_URL for the container. Both connect as the least-privilege `store` role,
# which owns the store database and cannot reach the agent's.
DEFAULT_DATABASE_URL = "postgresql+psycopg://store:store@localhost:5432/store"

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
    """The normalised origin, None when unset or blank, or ConfigError.

    CORS compares origins as exact strings, so the value is reduced to scheme://host[:port]
    in lower case. A wildcard, a list, a path or userinfo is refused rather than guessed at.
    The message never repeats the value: a mistyped URL can carry a password.
    """
    if value is None or not value.strip():
        return None
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        raise ConfigError(WEB_ORIGIN_RULE) from None
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or "@" in parts.netloc
        or "," in value
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or "?" in value
        or "#" in value
    ):
        raise ConfigError(WEB_ORIGIN_RULE)
    # urlsplit drops the brackets around an IPv6 literal; an origin keeps them.
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    origin = f"{parts.scheme}://{host}"
    return origin if port is None else f"{origin}:{port}"


def load_settings() -> Settings:
    # Only the exact string "true" enables the admin routes, so a typo such as "True" or
    # "1" fails closed instead of exposing reset and load.
    return Settings(
        database_url=os.environ.get("STORE_DATABASE_URL", DEFAULT_DATABASE_URL),
        enable_admin_routes=os.environ.get("ENABLE_ADMIN_ROUTES") == "true",
        web_origin=check_web_origin(os.environ.get("WEB_ORIGIN")),
    )
