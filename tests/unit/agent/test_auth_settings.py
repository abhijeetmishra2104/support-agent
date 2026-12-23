"""The agent's sign-in settings (feature 12, AC9, the agent's half).

ENVIRONMENT picks the rules: "production" requires SESSION_SECRET and STORE_SERVICE_TOKEN,
each at least 32 bytes and not the dev value; unset or "development" falls back to the
fixed dev values the dev compose file also uses; anything else stops the agent, so a typo
can never quietly turn the production checks off. A value under 32 bytes is refused
everywhere. Neither secret appears in the settings' repr or in an error message.
"""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine

from agent.config import (
    DEV_SESSION_SECRET,
    DEV_STORE_SERVICE_TOKEN,
    AgentSettings,
    ConfigError,
    check_environment,
    check_secret,
    load_settings,
)
from agent.db import make_engine, make_sessionmaker
from agent.service import AgentService
from tests.agent_fakes import FAKE_MODEL, ScriptedModel, default_store, store_client
from tests.conftest import UNREACHABLE_DATABASE_URL

AUTH_ENV = (
    "ENVIRONMENT",
    "SESSION_SECRET",
    "STORE_SERVICE_TOKEN",
    "LOGIN_RATE_LIMIT_PER_MINUTE",
)
OTHER_ENV = (
    "AGENT_DATABASE_URL",
    "BACKEND_URL",
    "AGENT_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "MODEL_REASONING_EFFORT",
    "EMBEDDING_MODEL",
    "WEB_ORIGIN",
    "DAILY_COST_LIMIT_USD",
    "MESSAGE_RATE_LIMIT_PER_MINUTE",
    "ALLOWED_HOSTS",
    "ENABLE_EVAL_MODES",
)
STRONG_SECRET = "prod-session-secret-9f8e7d6c5b4a39281706f5e4"  # gitleaks:allow
STRONG_TOKEN = "prod-store-service-token-1a2b3c4d5e6f708192a3"  # gitleaks:allow
EXACTLY_32 = "s" * 32
ONLY_31 = "s" * 31


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (*AUTH_ENV, *OTHER_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _production(env: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    env.setenv("ENVIRONMENT", "production")
    env.setenv("SESSION_SECRET", STRONG_SECRET)
    env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)
    return env


def _secret(value: str | None, *, production: bool, dev_value: str = DEV_SESSION_SECRET) -> str:
    return check_secret("SESSION_SECRET", value, production=production, dev_value=dev_value)


# The dev values


def test_the_dev_values_are_long_enough_and_distinct() -> None:
    assert len(DEV_SESSION_SECRET.encode()) >= 32
    assert len(DEV_STORE_SERVICE_TOKEN.encode()) >= 32
    assert DEV_SESSION_SECRET != DEV_STORE_SERVICE_TOKEN


# check_environment


@pytest.mark.parametrize("value", [None, "", "development"])
def test_unset_or_development_is_not_production(value: str | None) -> None:
    assert check_environment(value) is False


def test_production_is_production() -> None:
    assert check_environment("production") is True


@pytest.mark.parametrize("value", ["prod", "Production", "PRODUCTION", "staging", "test", "dev"])
def test_any_other_environment_refuses_to_start(value: str) -> None:
    with pytest.raises(ConfigError):
        check_environment(value)


# check_secret outside production


@pytest.mark.parametrize("value", [None, "", "   "])
def test_outside_production_an_unset_secret_falls_back_to_the_dev_value(
    value: str | None,
) -> None:
    assert _secret(value, production=False) == DEV_SESSION_SECRET


def test_outside_production_a_secret_of_32_bytes_is_used() -> None:
    assert _secret(EXACTLY_32, production=False) == EXACTLY_32


def test_outside_production_a_secret_of_31_bytes_is_refused() -> None:
    with pytest.raises(ConfigError):
        _secret(ONLY_31, production=False)


# check_secret in production


@pytest.mark.parametrize("value", [None, "", "   "])
def test_in_production_an_unset_secret_refuses_to_start(value: str | None) -> None:
    with pytest.raises(ConfigError, match="SESSION_SECRET"):
        _secret(value, production=True)


def test_in_production_a_secret_of_32_bytes_is_used() -> None:
    assert _secret(EXACTLY_32, production=True) == EXACTLY_32


def test_in_production_a_secret_of_31_bytes_is_refused() -> None:
    with pytest.raises(ConfigError):
        _secret(ONLY_31, production=True)


def test_in_production_the_dev_value_is_refused() -> None:
    with pytest.raises(ConfigError):
        _secret(DEV_SESSION_SECRET, production=True)


def test_the_length_is_counted_in_bytes_not_characters() -> None:
    sixteen_two_byte_chars = "é" * 16  # 32 bytes in UTF-8
    fifteen_and_one = "é" * 15 + "a"  # 31 bytes

    assert _secret(sixteen_two_byte_chars, production=True) == sixteen_two_byte_chars
    with pytest.raises(ConfigError):
        _secret(fifteen_and_one, production=True)


def test_a_refused_secret_is_never_quoted_in_the_error() -> None:
    short = "short-but-secret-x7q"
    with pytest.raises(ConfigError) as caught:
        _secret(short, production=True)

    assert short not in str(caught.value)


def test_the_error_names_the_variable_it_is_about() -> None:
    with pytest.raises(ConfigError, match="STORE_SERVICE_TOKEN"):
        check_secret(
            "STORE_SERVICE_TOKEN", None, production=True, dev_value=DEV_STORE_SERVICE_TOKEN
        )


# load_settings


def test_by_default_the_agent_runs_with_the_dev_values(clean_env: pytest.MonkeyPatch) -> None:
    settings = load_settings()

    assert settings.production is False
    assert settings.session_secret == DEV_SESSION_SECRET
    assert settings.store_service_token == DEV_STORE_SERVICE_TOKEN
    assert settings.login_rate_limit_per_minute is None


def test_production_with_both_secrets_reads_them(clean_env: pytest.MonkeyPatch) -> None:
    _production(clean_env)

    settings = load_settings()

    assert settings.production is True
    assert settings.session_secret == STRONG_SECRET
    assert settings.store_service_token == STRONG_TOKEN


@pytest.mark.parametrize("missing", ["SESSION_SECRET", "STORE_SERVICE_TOKEN"])
def test_production_without_a_secret_refuses_to_start(
    clean_env: pytest.MonkeyPatch, missing: str
) -> None:
    _production(clean_env).delenv(missing)

    with pytest.raises(ConfigError, match=missing):
        load_settings()


def test_production_with_the_dev_session_secret_refuses_to_start(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _production(clean_env).setenv("SESSION_SECRET", DEV_SESSION_SECRET)

    with pytest.raises(ConfigError):
        load_settings()


def test_production_with_the_dev_service_token_refuses_to_start(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _production(clean_env).setenv("STORE_SERVICE_TOKEN", DEV_STORE_SERVICE_TOKEN)

    with pytest.raises(ConfigError):
        load_settings()


def test_an_unknown_environment_refuses_to_start(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ENVIRONMENT", "prod")

    with pytest.raises(ConfigError):
        load_settings()


def test_a_short_session_secret_refuses_to_start_even_in_development(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("SESSION_SECRET", ONLY_31)

    with pytest.raises(ConfigError):
        load_settings()


def test_secrets_set_in_development_are_used(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("SESSION_SECRET", STRONG_SECRET)
    clean_env.setenv("STORE_SERVICE_TOKEN", STRONG_TOKEN)

    settings = load_settings()

    assert (settings.session_secret, settings.store_service_token) == (STRONG_SECRET, STRONG_TOKEN)


def test_the_login_rate_limit_is_read_from_the_environment(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("LOGIN_RATE_LIMIT_PER_MINUTE", "10")

    assert load_settings().login_rate_limit_per_minute == 10


def test_an_empty_login_rate_limit_means_no_limit(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LOGIN_RATE_LIMIT_PER_MINUTE", "")

    assert load_settings().login_rate_limit_per_minute is None


@pytest.mark.parametrize("value", ["0", "-1", "ten", "1.5", "10001"])
def test_an_invalid_login_rate_limit_refuses_to_start(
    clean_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_env.setenv("LOGIN_RATE_LIMIT_PER_MINUTE", value)

    with pytest.raises(ConfigError):
        load_settings()


def test_the_login_limit_is_separate_from_the_message_limit(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MESSAGE_RATE_LIMIT_PER_MINUTE", "30")

    settings = load_settings()

    assert settings.message_rate_limit_per_minute == 30
    assert settings.login_rate_limit_per_minute is None


# Secrets stay out of logs


def test_neither_secret_appears_in_the_settings_repr() -> None:
    settings = AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://127.0.0.1:1",
        agent_model="fake-model",
        session_secret=STRONG_SECRET,
        store_service_token=STRONG_TOKEN,
    )

    text = repr(settings)
    assert STRONG_SECRET not in text
    assert STRONG_TOKEN not in text


def test_the_secrets_from_the_environment_are_not_in_the_repr(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _production(clean_env)

    text = repr(load_settings())

    assert STRONG_SECRET not in text
    assert STRONG_TOKEN not in text


# Review fix A4: production never runs the eval-only modes (full-history and memory-off
# conversations), even if ENABLE_EVAL_MODES is set by mistake.


def test_production_with_eval_modes_on_refuses_to_start(clean_env: pytest.MonkeyPatch) -> None:
    _production(clean_env).setenv("ENABLE_EVAL_MODES", "true")

    with pytest.raises(ConfigError, match="ENABLE_EVAL_MODES"):
        load_settings()


@pytest.mark.parametrize("value", [None, "", "false", "TRUE", "1"], ids=repr)
def test_production_with_eval_modes_off_starts(
    clean_env: pytest.MonkeyPatch, value: str | None
) -> None:
    env = _production(clean_env)
    if value is not None:
        env.setenv("ENABLE_EVAL_MODES", value)

    settings = load_settings()

    assert (settings.production, settings.enable_eval_modes) == (True, False)


@pytest.mark.parametrize("environment", [None, "development"], ids=["unset", "development"])
def test_development_still_allows_eval_modes(
    clean_env: pytest.MonkeyPatch, environment: str | None
) -> None:
    if environment is not None:
        clean_env.setenv("ENVIRONMENT", environment)
    clean_env.setenv("ENABLE_EVAL_MODES", "true")

    settings = load_settings()

    assert (settings.production, settings.enable_eval_modes) == (False, True)


def test_the_eval_mode_refusal_never_quotes_a_secret(clean_env: pytest.MonkeyPatch) -> None:
    _production(clean_env).setenv("ENABLE_EVAL_MODES", "true")

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert STRONG_SECRET not in str(raised.value)
    assert STRONG_TOKEN not in str(raised.value)


# Review fix: create_app refuses production settings with eval modes on, like the store's
# create_app does for admin routes, so settings built in code cannot skip load_settings' check.


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine(UNREACHABLE_DATABASE_URL)
    yield engine
    engine.dispose()


def _app_settings(*, production: bool, enable_eval_modes: bool) -> AgentSettings:
    return AgentSettings(
        database_url=UNREACHABLE_DATABASE_URL,
        backend_url="http://store.test",
        agent_model=FAKE_MODEL,
        openai_api_key="test-key-not-real",
        embedding_model="fake-embedding-model",
        production=production,
        enable_eval_modes=enable_eval_modes,
        session_secret=STRONG_SECRET,
        store_service_token=STRONG_TOKEN,
    )


def _service(engine: Engine) -> AgentService:
    return AgentService(
        sessions=make_sessionmaker(engine),
        model=ScriptedModel(),
        store=store_client(default_store().transport),
    )


def test_create_app_refuses_production_settings_with_eval_modes(engine: Engine) -> None:
    from agent.api import create_app

    settings = _app_settings(production=True, enable_eval_modes=True)

    with pytest.raises(ConfigError, match="ENABLE_EVAL_MODES"):
        create_app(settings, service=_service(engine))


@pytest.mark.parametrize(
    ("production", "enable_eval_modes"),
    [(True, False), (False, True), (False, False)],
    ids=["production", "development-with-eval-modes", "development"],
)
def test_create_app_accepts_eval_modes_only_outside_production(
    engine: Engine, production: bool, enable_eval_modes: bool
) -> None:
    from agent.api import create_app

    settings = _app_settings(production=production, enable_eval_modes=enable_eval_modes)

    assert create_app(settings, service=_service(engine)) is not None
