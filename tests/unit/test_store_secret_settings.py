"""The store's ENVIRONMENT and STORE_SERVICE_TOKEN settings (feature 12, AC9 store half).

ENVIRONMENT is "production" for production rules; unset, empty or "development" means
development; anything else stops the store from starting, so a typo cannot quietly turn
the production rules off.

STORE_SERVICE_TOKEN is the token the agent sends. Outside production an unset or empty
value falls back to the fixed development token (the same one docker-compose.yml and the
agent use). In production it must be set, at least 32 bytes and not the development
token. A value under 32 bytes is refused everywhere. Errors name the setting but never
repeat its value, and the token never appears in the settings' repr.

`check_environment` and `check_service_token` are imported inside the tests, so a missing
name fails these tests alone instead of stopping the whole run at collection.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, load_settings
from backend.main import create_app
from tests.conftest import (
    STORE_TEST_SERVICE_TOKEN,
    STORE_TEST_URL,
    UNREACHABLE_DATABASE_URL,
    store_auth_headers,
)

DEV_STORE_SERVICE_TOKEN = "dev-store-service-token-not-for-production-0001"  # gitleaks:allow
STRONG_TOKEN = "prod-token-" + "f" * 40  # gitleaks:allow
TOKEN_32_BYTES = "t" * 32
TOKEN_31_BYTES = "secret-marker-5803-" + "t" * 12
TOKEN_REQUIRED = {
    "code": "service_token_required",
    "message": "This route needs the store's service token.",
}


def _config_error() -> type[Exception]:
    from backend.config import ConfigError

    return ConfigError


def check_environment(value: str | None) -> bool:
    from backend.config import check_environment

    return check_environment(value)


def check_service_token(value: str | None, *, production: bool) -> str:
    from backend.config import check_service_token

    return check_service_token(value, production=production)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.setenv("STORE_DATABASE_URL", UNREACHABLE_DATABASE_URL)
    for name in (
        "ENVIRONMENT",
        "STORE_SERVICE_TOKEN",
        "WEB_ORIGIN",
        "ALLOWED_HOSTS",
        "ENABLE_ADMIN_ROUTES",
    ):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch


# The development token


def test_the_development_token_is_the_shared_fixed_value() -> None:
    import backend.config

    assert backend.config.DEV_STORE_SERVICE_TOKEN == DEV_STORE_SERVICE_TOKEN


def test_the_development_token_is_at_least_32_bytes() -> None:
    assert len(DEV_STORE_SERVICE_TOKEN.encode()) >= 32


# ENVIRONMENT


@pytest.mark.parametrize("value", [None, "", "development"], ids=["unset", "empty", "development"])
def test_check_environment_reads_development(value: str | None) -> None:
    assert check_environment(value) is False


def test_check_environment_reads_production() -> None:
    assert check_environment("production") is True


@pytest.mark.parametrize(
    "value", ["prod", "Production", "PRODUCTION", " production", "staging", "dev", "test"]
)
def test_check_environment_refuses_any_other_value(value: str) -> None:
    with pytest.raises(_config_error()) as raised:
        check_environment(value)

    assert "ENVIRONMENT" in str(raised.value)


def test_environment_is_development_when_unset(env: pytest.MonkeyPatch) -> None:
    assert load_settings().production is False


def test_environment_production_is_read_from_the_environment(env: pytest.MonkeyPatch) -> None:
    env.setenv("ENVIRONMENT", "production")
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)

    assert load_settings().production is True


def test_an_unknown_environment_stops_the_store_from_starting(env: pytest.MonkeyPatch) -> None:
    env.setenv("ENVIRONMENT", "prod")

    with pytest.raises(_config_error()):
        create_app()


# STORE_SERVICE_TOKEN outside production


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_development_falls_back_to_the_development_token(value: str | None) -> None:
    assert check_service_token(value, production=False) == DEV_STORE_SERVICE_TOKEN


def test_development_uses_a_token_that_is_set() -> None:
    assert check_service_token(STRONG_TOKEN, production=False) == STRONG_TOKEN


def test_development_accepts_the_development_token_written_out() -> None:
    assert check_service_token(DEV_STORE_SERVICE_TOKEN, production=False) == (
        DEV_STORE_SERVICE_TOKEN
    )


def test_a_token_of_exactly_32_bytes_is_accepted() -> None:
    assert check_service_token(TOKEN_32_BYTES, production=False) == TOKEN_32_BYTES


@pytest.mark.parametrize("production", [False, True], ids=["development", "production"])
def test_a_token_under_32_bytes_is_refused_everywhere(production: bool) -> None:
    assert len(TOKEN_31_BYTES.encode()) == 31

    with pytest.raises(_config_error()) as raised:
        check_service_token(TOKEN_31_BYTES, production=production)

    assert "STORE_SERVICE_TOKEN" in str(raised.value)


def test_the_length_is_counted_in_bytes_not_characters() -> None:
    # 16 two-byte characters: 32 bytes, so long enough, though only 16 characters.
    token = "é" * 16

    assert check_service_token(token, production=False) == token


def test_development_with_no_token_still_needs_the_token_on_requests(
    env: pytest.MonkeyPatch,
) -> None:
    # The fallback is a known value, not "no check": requests without it are refused.
    # The database is unreachable, so a request let through fails as a 500, not a 401.
    with TestClient(create_app(), base_url=STORE_TEST_URL, raise_server_exceptions=False) as client:
        without = client.get("/customers")
        with_dev_token = client.get(
            "/customers", headers=store_auth_headers(DEV_STORE_SERVICE_TOKEN)
        )

    assert without.status_code == 401
    assert with_dev_token.status_code != 401


def test_the_environment_token_is_used_by_the_app(env: pytest.MonkeyPatch) -> None:
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)

    # The database is unreachable, so a request let through fails as a 500, not a 401.
    with TestClient(create_app(), base_url=STORE_TEST_URL, raise_server_exceptions=False) as client:
        with_dev_token = client.get(
            "/customers", headers=store_auth_headers(DEV_STORE_SERVICE_TOKEN)
        )
        with_its_token = client.get("/customers", headers=store_auth_headers(STRONG_TOKEN))

    assert with_dev_token.status_code == 401
    assert with_its_token.status_code != 401


# STORE_SERVICE_TOKEN in production


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_production_refuses_a_missing_token(value: str | None) -> None:
    with pytest.raises(_config_error()) as raised:
        check_service_token(value, production=True)

    assert "STORE_SERVICE_TOKEN" in str(raised.value)


def test_production_refuses_the_development_token() -> None:
    with pytest.raises(_config_error()) as raised:
        check_service_token(DEV_STORE_SERVICE_TOKEN, production=True)

    assert "STORE_SERVICE_TOKEN" in str(raised.value)


def test_production_accepts_a_strong_token() -> None:
    assert check_service_token(STRONG_TOKEN, production=True) == STRONG_TOKEN


def test_production_without_a_token_stops_the_store_from_starting(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("ENVIRONMENT", "production")

    with pytest.raises(_config_error()):
        create_app()


def test_production_with_the_development_token_stops_the_store_from_starting(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("ENVIRONMENT", "production")
    env.setenv("STORE_SERVICE_TOKEN", DEV_STORE_SERVICE_TOKEN)

    with pytest.raises(_config_error()):
        load_settings()


def test_production_reads_the_token_from_the_environment(env: pytest.MonkeyPatch) -> None:
    env.setenv("ENVIRONMENT", "production")
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)

    assert load_settings().service_token == STRONG_TOKEN


# Never repeated


@pytest.mark.parametrize("production", [False, True], ids=["development", "production"])
def test_a_refused_token_is_not_repeated_in_the_error(production: bool) -> None:
    with pytest.raises(_config_error()) as raised:
        check_service_token(TOKEN_31_BYTES, production=production)

    assert "5803" not in str(raised.value)


def test_a_refused_environment_is_not_repeated_in_the_error() -> None:
    with pytest.raises(_config_error()) as raised:
        check_environment("marker-9917")

    assert "9917" not in str(raised.value)


def test_the_token_is_not_in_the_settings_repr() -> None:
    settings = Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=False,
        service_token=STRONG_TOKEN,
    )

    assert STRONG_TOKEN not in repr(settings)
    assert STRONG_TOKEN not in str(settings)


def test_the_loaded_token_is_not_in_the_settings_repr(env: pytest.MonkeyPatch) -> None:
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)

    assert STRONG_TOKEN not in repr(load_settings())


# The check needs no database


def test_a_refusal_is_answered_without_the_database() -> None:
    # The database is unreachable: touching it would be a 500, not a 401.
    settings = Settings(
        database_url=UNREACHABLE_DATABASE_URL,
        enable_admin_routes=False,
        service_token=STORE_TEST_SERVICE_TOKEN,
    )
    with TestClient(
        create_app(settings), base_url=STORE_TEST_URL, raise_server_exceptions=False
    ) as client:
        response = client.post("/orders/1/refunds", content=b"\x00not json at all")

    assert response.status_code == 401
    assert response.json() == TOKEN_REQUIRED
