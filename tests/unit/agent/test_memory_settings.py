"""The service needs an embedding model name to start (feature 06).

Like AGENT_MODEL, EMBEDDING_MODEL is never defaulted in code. The real service builds its
embedding client from it and refuses to start without it, so memory is never silently off.
"""

from __future__ import annotations

import dataclasses

import pytest

from agent.config import AgentSettings, ConfigError, load_settings
from tests.conftest import UNREACHABLE_DATABASE_URL

FAKE_KEY = "sk-test-not-a-real-key-90210"
EMBEDDING_MODEL = "nomic-embed-text"


def _settings(embedding_model: str = "") -> AgentSettings:
    return AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://127.0.0.1:1",
        agent_model="fake-model",
        openai_api_key=FAKE_KEY,
        embedding_model=embedding_model,
    )


def test_embedding_model_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", f"  {EMBEDDING_MODEL}\n")

    assert load_settings().embedding_model == EMBEDDING_MODEL


def test_service_refuses_to_start_without_an_embedding_model() -> None:
    import agent.service

    with pytest.raises(ConfigError) as raised:
        agent.service.build_service(_settings())

    assert "EMBEDDING_MODEL" in str(raised.value)
    assert FAKE_KEY not in str(raised.value)


def test_app_refuses_to_start_without_an_embedding_model() -> None:
    from agent.api import create_app

    with pytest.raises(ConfigError):
        create_app(_settings())


def test_service_builds_its_embedding_client_with_the_model_key_and_768_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent.service

    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def recording_client(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(agent.service, "make_openai_embedding_client", recording_client)
    settings = dataclasses.replace(
        _settings(EMBEDDING_MODEL), openai_base_url="http://localhost:11434/v1"
    )

    agent.service.build_service(settings)

    [(args, kwargs)] = calls
    assert args == (FAKE_KEY, EMBEDDING_MODEL)
    assert kwargs == {"base_url": "http://localhost:11434/v1", "dimensions": 768}


# Review fix A2: full-history mode is for the evals only, behind ENABLE_EVAL_MODES


def test_eval_modes_are_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENABLE_EVAL_MODES", raising=False)

    assert load_settings().enable_eval_modes is False


@pytest.mark.parametrize(("value", "enabled"), [("true", True), ("false", False), ("", False)])
def test_eval_modes_follow_the_setting(
    monkeypatch: pytest.MonkeyPatch, value: str, enabled: bool
) -> None:
    # The same rule as the backend's ENABLE_ADMIN_ROUTES: only "true" turns it on.
    monkeypatch.setenv("ENABLE_EVAL_MODES", value)

    assert load_settings().enable_eval_modes is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_the_service_is_built_with_the_eval_modes_setting(enabled: bool) -> None:
    import agent.service

    settings = dataclasses.replace(_settings(EMBEDDING_MODEL), enable_eval_modes=enabled)

    service = agent.service.build_service(settings)

    assert service.enable_eval_modes is enabled
