"""ALLOWED_HOSTS on the agent API (feature 08): a deployed demo's own domain can be added to
the Host check, the defaults stay, and every other Host is still refused with 400. A value
the check refuses stops the agent from starting.

No database is needed: /health never touches it. The cases live in allowed_hosts_cases.py,
shared with the store's check.
"""

import dataclasses
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from agent.config import AgentSettings, ConfigError, load_settings
from agent.db import make_engine, make_sessionmaker
from agent.service import AgentService
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, default_store, store_client
from tests.conftest import UNREACHABLE_DATABASE_URL
from tests.unit.allowed_hosts_cases import (
    ACCEPTED_HOSTS,
    BLANK_HOSTS,
    EXTRA_HOST,
    FOREIGN_HOST,
    REFUSED_HOSTS,
    SECRET_HOSTS,
    SECRET_PARTS,
)

LOCAL = "http://localhost"
HOST_ENV = ("ALLOWED_HOSTS", "WEB_ORIGIN", "MESSAGE_RATE_LIMIT_PER_MINUTE", "DAILY_COST_LIMIT_USD")


def check_allowed_hosts(value: str | None) -> tuple[str, ...]:
    from agent.config import check_allowed_hosts

    return check_allowed_hosts(value)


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
    with pytest.raises(ConfigError) as raised:
        check_allowed_hosts(value)

    assert "ALLOWED_HOSTS" in str(raised.value)


def test_check_allowed_hosts_never_echoes_the_refused_value() -> None:
    with pytest.raises(ConfigError) as raised:
        check_allowed_hosts(SECRET_HOSTS)

    for part in SECRET_PARTS:
        assert part not in str(raised.value)


# Settings


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in HOST_ENV:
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

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "ALLOWED_HOSTS" in str(raised.value)


# The Host check with extra hosts


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine(UNREACHABLE_DATABASE_URL)
    yield engine
    engine.dispose()


def _service(engine: Engine) -> AgentService:
    return AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(default_store().transport),
    )


def _app(engine: Engine, extra_hosts: tuple[str, ...]) -> FastAPI:
    from agent.api import create_app

    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
    )
    settings = dataclasses.replace(settings, allowed_hosts=extra_hosts)
    return create_app(settings, service=_service(engine))


@pytest.fixture
def client(engine: Engine) -> Iterator[TestClient]:
    with TestClient(
        _app(engine, (EXTRA_HOST,)), base_url=LOCAL, raise_server_exceptions=False
    ) as client:
        yield client


@pytest.mark.parametrize("host", [EXTRA_HOST, f"{EXTRA_HOST}:8001", f"{EXTRA_HOST}:443"])
def test_an_extra_host_is_accepted(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"host": host})

    assert response.status_code == 200


@pytest.mark.parametrize("host", ["localhost", "localhost:8001", "127.0.0.1:8001", "agent:8001"])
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
    clean_env: pytest.MonkeyPatch, engine: Engine
) -> None:
    from agent.api import create_app

    clean_env.setenv("ALLOWED_HOSTS", EXTRA_HOST)

    with TestClient(create_app(service=_service(engine)), base_url=LOCAL) as client:
        extra = client.get("/health", headers={"host": EXTRA_HOST})
        foreign = client.get("/health", headers={"host": FOREIGN_HOST})

    assert extra.status_code == 200
    assert foreign.status_code == 400


def test_an_app_built_from_the_environment_refuses_to_start_with_a_wildcard(
    clean_env: pytest.MonkeyPatch, engine: Engine
) -> None:
    from agent.api import create_app

    clean_env.setenv("ALLOWED_HOSTS", "*")

    with pytest.raises(ConfigError):
        create_app(service=_service(engine))


def test_hosts_passed_to_create_app_replace_the_settings_and_defaults(engine: Engine) -> None:
    from agent.api import create_app

    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
    )
    settings = dataclasses.replace(settings, allowed_hosts=(EXTRA_HOST,))
    app = create_app(settings, service=_service(engine), allowed_hosts=["other.example"])

    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        passed = client.get("/health", headers={"host": "other.example"})
        from_settings = client.get("/health", headers={"host": EXTRA_HOST})
        default = client.get("/health", headers={"host": "localhost"})

    assert passed.status_code == 200
    assert (from_settings.status_code, default.status_code) == (400, 400)
