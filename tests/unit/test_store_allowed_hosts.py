"""ALLOWED_HOSTS on the store API (feature 08): the same rules as the agent's. A deployed
demo's domain can be added to the Host check, localhost, 127.0.0.1 and backend stay, and
every other Host is still refused with 400. A refused value stops the store from starting.

The app is built against an unreachable database: /health never needs one. The cases live
in allowed_hosts_cases.py, shared with the agent's check.
"""

import dataclasses
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, load_settings
from backend.main import create_app
from tests.conftest import STORE_TEST_URL, UNREACHABLE_DATABASE_URL
from tests.unit.allowed_hosts_cases import (
    ACCEPTED_HOSTS,
    BLANK_HOSTS,
    EXTRA_HOST,
    FOREIGN_HOST,
    REFUSED_HOSTS,
    SECRET_HOSTS,
    SECRET_PARTS,
)


def check_allowed_hosts(value: str | None) -> tuple[str, ...]:
    from backend.config import check_allowed_hosts

    return check_allowed_hosts(value)


def _config_error() -> type[Exception]:
    from backend.config import ConfigError

    return ConfigError


# check_allowed_hosts


@pytest.mark.parametrize(("value", "expected"), ACCEPTED_HOSTS.values(), ids=ACCEPTED_HOSTS.keys())
def test_check_allowed_hosts_accepts_dns_names_and_ipv4(
    value: str, expected: tuple[str, ...]
) -> None:
    assert check_allowed_hosts(value) == expected


@pytest.mark.parametrize("value", BLANK_HOSTS.values(), ids=BLANK_HOSTS.keys())
def test_check_allowed_hosts_treats_unset_or_blank_as_no_extra_hosts(value: str | None) -> None:
    assert check_allowed_hosts(value) == ()


@pytest.mark.parametrize("value", REFUSED_HOSTS.values(), ids=REFUSED_HOSTS.keys())
def test_check_allowed_hosts_refuses_wildcards_ports_schemes_and_too_many(value: str) -> None:
    with pytest.raises(_config_error()) as raised:
        check_allowed_hosts(value)

    assert "ALLOWED_HOSTS" in str(raised.value)


def test_check_allowed_hosts_never_echoes_the_refused_value() -> None:
    with pytest.raises(_config_error()) as raised:
        check_allowed_hosts(SECRET_HOSTS)

    for part in SECRET_PARTS:
        assert part not in str(raised.value)


# Settings


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("STORE_DATABASE_URL", UNREACHABLE_DATABASE_URL)
    # ENVIRONMENT and STORE_SERVICE_TOKEN too (feature 12): a shell set up for production
    # would otherwise stop create_app() before the Host check is reached.
    for name in (
        "ALLOWED_HOSTS",
        "WEB_ORIGIN",
        "ENABLE_ADMIN_ROUTES",
        "ENVIRONMENT",
        "STORE_SERVICE_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_allowed_hosts_default_to_none_extra(clean_env: pytest.MonkeyPatch) -> None:
    assert load_settings().allowed_hosts == ()


def test_allowed_hosts_are_read_from_the_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ALLOWED_HOSTS", "chat.example,api.example")

    assert load_settings().allowed_hosts == ("chat.example", "api.example")


@pytest.mark.parametrize("value", REFUSED_HOSTS.values(), ids=REFUSED_HOSTS.keys())
def test_an_invalid_allowed_hosts_value_stops_start_up(
    clean_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_env.setenv("ALLOWED_HOSTS", value)

    with pytest.raises(_config_error()) as raised:
        load_settings()

    assert "ALLOWED_HOSTS" in str(raised.value)


# The Host check with extra hosts


def _settings(extra_hosts: tuple[str, ...]) -> Settings:
    settings = Settings(database_url=UNREACHABLE_DATABASE_URL, enable_admin_routes=False)
    return dataclasses.replace(settings, allowed_hosts=extra_hosts)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(
        create_app(_settings((EXTRA_HOST,))), base_url=STORE_TEST_URL, raise_server_exceptions=False
    ) as client:
        yield client


@pytest.mark.parametrize("host", [EXTRA_HOST, f"{EXTRA_HOST}:8000", f"{EXTRA_HOST}:443"])
def test_an_extra_host_is_accepted(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"host": host})

    assert response.status_code == 200


@pytest.mark.parametrize("host", ["localhost", "localhost:8000", "127.0.0.1:8000", "backend:8000"])
def test_the_default_hosts_are_still_accepted_with_an_extra_one(
    client: TestClient, host: str
) -> None:
    response = client.get("/health", headers={"host": host})

    assert response.status_code == 200


@pytest.mark.parametrize(
    "host", [FOREIGN_HOST, f"{EXTRA_HOST}.{FOREIGN_HOST}", f"api.{EXTRA_HOST}", "testserver"]
)
def test_other_hosts_are_still_refused_with_an_extra_one(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"host": host})

    assert response.status_code == 400


def test_an_app_built_from_the_environment_accepts_the_extra_host(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("ALLOWED_HOSTS", EXTRA_HOST)

    with TestClient(create_app(), base_url=STORE_TEST_URL) as client:
        extra = client.get("/health", headers={"host": EXTRA_HOST})
        foreign = client.get("/health", headers={"host": FOREIGN_HOST})

    assert extra.status_code == 200
    assert foreign.status_code == 400


def test_an_app_built_from_the_environment_refuses_to_start_with_a_wildcard(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("ALLOWED_HOSTS", "*")

    with pytest.raises(_config_error()):
        create_app()


def test_hosts_passed_to_create_app_replace_the_settings_and_defaults() -> None:
    app = create_app(_settings((EXTRA_HOST,)), allowed_hosts=["other.example"])

    with TestClient(app, base_url=STORE_TEST_URL, raise_server_exceptions=False) as client:
        passed = client.get("/health", headers={"host": "other.example"})
        from_settings = client.get("/health", headers={"host": EXTRA_HOST})
        default = client.get("/health", headers={"host": "localhost"})

    assert passed.status_code == 200
    assert (from_settings.status_code, default.status_code) == (400, 400)
