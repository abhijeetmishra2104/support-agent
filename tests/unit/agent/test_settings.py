"""Agent settings come from the environment, and the service will not start without a model
name and an API key.

The model client and app are imported inside the tests that need them, so the settings tests
run on their own.
"""

import dataclasses

import pytest

from agent.config import (
    DEFAULT_BACKEND_URL,
    DEFAULT_DATABASE_URL,
    AgentSettings,
    ConfigError,
    load_settings,
)
from tests.conftest import UNREACHABLE_DATABASE_URL

SETTINGS_ENV = ("AGENT_DATABASE_URL", "BACKEND_URL", "AGENT_MODEL", "OPENAI_API_KEY")
FAKE_KEY = "sk-test-not-a-real-key-31337"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in SETTINGS_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _settings(agent_model: str = "fake-model", openai_api_key: str = FAKE_KEY) -> AgentSettings:
    return AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://127.0.0.1:1",
        agent_model=agent_model,
        openai_api_key=openai_api_key,
    )


def test_defaults_point_at_local_services_and_leave_model_and_key_empty(
    clean_env: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()

    assert settings == AgentSettings(
        database_url=DEFAULT_DATABASE_URL,
        backend_url=DEFAULT_BACKEND_URL,
        agent_model="",
        openai_api_key="",
    )
    assert DEFAULT_DATABASE_URL == "postgresql+psycopg://agent:agent@localhost:5432/agent"
    assert DEFAULT_BACKEND_URL == "http://localhost:8000"


def test_values_are_read_from_the_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AGENT_DATABASE_URL", "postgresql+psycopg://a:b@db:5432/agent")
    clean_env.setenv("BACKEND_URL", "http://backend:8000")
    clean_env.setenv("AGENT_MODEL", "some-model")
    clean_env.setenv("OPENAI_API_KEY", FAKE_KEY)

    settings = load_settings()

    assert settings.database_url == "postgresql+psycopg://a:b@db:5432/agent"
    assert settings.backend_url == "http://backend:8000"
    assert settings.agent_model == "some-model"
    assert settings.openai_api_key == FAKE_KEY


def test_model_and_key_are_stripped_of_surrounding_whitespace(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("AGENT_MODEL", "  some-model\n")
    clean_env.setenv("OPENAI_API_KEY", f" {FAKE_KEY} ")

    settings = load_settings()

    assert settings.agent_model == "some-model"
    assert settings.openai_api_key == FAKE_KEY


def test_whitespace_only_model_and_key_count_as_empty(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("AGENT_MODEL", "   ")
    clean_env.setenv("OPENAI_API_KEY", "\t\n")

    settings = load_settings()

    assert settings.agent_model == ""
    assert settings.openai_api_key == ""


def test_api_key_never_appears_in_the_settings_repr() -> None:
    settings = _settings()

    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)


def test_settings_are_immutable() -> None:
    settings = _settings()

    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.agent_model = "other"  # type: ignore[misc]


# Refusing to start without a model or key


@pytest.mark.parametrize(
    ("api_key", "model"),
    [("", "fake-model"), (FAKE_KEY, ""), ("", "")],
    ids=["key", "model", "both"],
)
def test_model_client_refuses_an_empty_key_or_model(api_key: str, model: str) -> None:
    from agent.llm import make_openai_model_client

    with pytest.raises(ConfigError):
        make_openai_model_client(api_key, model)


def test_config_error_never_quotes_the_api_key() -> None:
    from agent.llm import make_openai_model_client

    with pytest.raises(ConfigError) as raised:
        make_openai_model_client(FAKE_KEY, "")

    assert FAKE_KEY not in str(raised.value)


@pytest.mark.parametrize(
    "settings",
    [_settings(agent_model=""), _settings(openai_api_key="")],
    ids=["no-model", "no-key"],
)
def test_app_refuses_to_start_without_model_or_key(settings: AgentSettings) -> None:
    from agent.api import create_app

    with pytest.raises(ConfigError):
        create_app(settings)


def test_app_built_from_the_environment_refuses_to_start_without_a_model(
    clean_env: pytest.MonkeyPatch,
) -> None:
    from agent.api import create_app

    clean_env.setenv("AGENT_DATABASE_URL", UNREACHABLE_DATABASE_URL)
    clean_env.setenv("OPENAI_API_KEY", FAKE_KEY)

    with pytest.raises(ConfigError):
        create_app()
