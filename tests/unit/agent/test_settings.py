"""Agent settings come from the environment, and the service will not start without a model
name and an API key (and, since feature 06, an embedding model name).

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

SETTINGS_ENV = (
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
    # Feature 12: the dev values apply only while these are unset.
    "ENVIRONMENT",
    "SESSION_SECRET",
    "STORE_SERVICE_TOKEN",
    "LOGIN_RATE_LIMIT_PER_MINUTE",
    # Feature 16: the model's context size.
    "MODEL_CONTEXT_TOKENS",
)
OLLAMA_URL = "http://host.docker.internal:11434/v1"
FAKE_KEY = "sk-test-not-a-real-key-31337"
FAKE_EMBEDDING_MODEL = "fake-embedding-model"
EMBEDDING_DIMENSIONS = 768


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
        embedding_model=FAKE_EMBEDDING_MODEL,
    )


def test_defaults_point_at_local_services_and_leave_model_and_key_empty(
    clean_env: pytest.MonkeyPatch,
) -> None:
    # Imported here so the other settings tests still run without the feature 12 names.
    from agent.config import DEV_SESSION_SECRET, DEV_STORE_SERVICE_TOKEN

    settings = load_settings()

    assert settings == AgentSettings(
        database_url=DEFAULT_DATABASE_URL,
        backend_url=DEFAULT_BACKEND_URL,
        agent_model="",
        openai_api_key="",
        embedding_model="",
        session_secret=DEV_SESSION_SECRET,
        store_service_token=DEV_STORE_SERVICE_TOKEN,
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


# Local models (feature 00): an optional base URL and reasoning effort


def test_base_url_and_reasoning_effort_default_to_unset(clean_env: pytest.MonkeyPatch) -> None:
    settings = load_settings()

    assert settings.openai_base_url is None
    assert settings.reasoning_effort is None


def test_base_url_and_reasoning_effort_are_read_from_the_environment(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("OPENAI_BASE_URL", OLLAMA_URL)
    clean_env.setenv("MODEL_REASONING_EFFORT", "none")

    settings = load_settings()

    assert settings.openai_base_url == OLLAMA_URL
    assert settings.reasoning_effort == "none"


@pytest.mark.parametrize("value", ["", "   ", "\t\n"], ids=["empty", "spaces", "whitespace"])
def test_an_empty_base_url_or_reasoning_effort_counts_as_unset(
    clean_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_env.setenv("OPENAI_BASE_URL", value)
    clean_env.setenv("MODEL_REASONING_EFFORT", value)

    settings = load_settings()

    assert settings.openai_base_url is None
    assert settings.reasoning_effort is None


def test_base_url_and_reasoning_effort_are_stripped(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("OPENAI_BASE_URL", f"  {OLLAMA_URL}\n")
    clean_env.setenv("MODEL_REASONING_EFFORT", " low ")

    settings = load_settings()

    assert settings.openai_base_url == OLLAMA_URL
    assert settings.reasoning_effort == "low"


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high"])
def test_a_single_lower_case_word_is_a_valid_reasoning_effort(
    clean_env: pytest.MonkeyPatch, effort: str
) -> None:
    clean_env.setenv("MODEL_REASONING_EFFORT", effort)

    assert load_settings().reasoning_effort == effort


@pytest.mark.parametrize(
    "effort",
    ["High!", "two words", "LOW", "low;rm", "none\nhigh", "1"],
    ids=["punctuation", "two-words", "upper-case", "semicolon", "newline", "digit"],
)
def test_an_invalid_reasoning_effort_refuses_to_start_with_a_clear_message(
    clean_env: pytest.MonkeyPatch, effort: str
) -> None:
    clean_env.setenv("MODEL_REASONING_EFFORT", effort)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "MODEL_REASONING_EFFORT" in str(raised.value)


Call = tuple[tuple[object, ...], dict[str, object]]


def _record_clients(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Call], list[Call]]:
    """Replace both client factories in the service; return their calls (model, embedding)."""
    import agent.service

    model_calls: list[Call] = []
    embedding_calls: list[Call] = []

    def model_client(*args: object, **kwargs: object) -> object:
        model_calls.append((args, kwargs))
        return object()

    def embedding_client(*args: object, **kwargs: object) -> object:
        embedding_calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(agent.service, "make_openai_model_client", model_client)
    monkeypatch.setattr(agent.service, "make_openai_embedding_client", embedding_client)
    return model_calls, embedding_calls


def test_the_service_builds_its_model_client_with_the_base_url_and_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent.service

    model_calls, embedding_calls = _record_clients(monkeypatch)
    settings = dataclasses.replace(_settings(), openai_base_url=OLLAMA_URL, reasoning_effort="none")

    agent.service.build_service(settings)

    [(args, kwargs)] = model_calls
    assert args == (FAKE_KEY, "fake-model")
    assert kwargs == {"base_url": OLLAMA_URL, "reasoning_effort": "none"}
    # The embedding client uses the same key and base URL, with its own model.
    assert embedding_calls == [
        (
            (FAKE_KEY, FAKE_EMBEDDING_MODEL),
            {"base_url": OLLAMA_URL, "dimensions": EMBEDDING_DIMENSIONS},
        )
    ]


def test_the_service_passes_unset_settings_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.service

    model_calls, embedding_calls = _record_clients(monkeypatch)

    agent.service.build_service(_settings())

    assert [kwargs for _, kwargs in model_calls] == [{"base_url": None, "reasoning_effort": None}]
    assert [kwargs for _, kwargs in embedding_calls] == [
        {"base_url": None, "dimensions": EMBEDDING_DIMENSIONS}
    ]


# The base URL check: plain http only to this machine or the Docker host


ACCEPTED_BASE_URLS = {
    "localhost": "http://localhost:11434/v1",
    "loopback-v4": "http://127.0.0.1:11434/v1",
    "loopback-v6": "http://[::1]:11434/v1",
    "docker-host": "http://host.docker.internal:11434/v1",
    "https": "https://example.com/v1",
}
REFUSED_BASE_URLS = {
    "remote-http": "http://example.com/v1",
    "private-ip-http": "http://10.0.0.5:11434/v1",
    "ftp": "ftp://localhost/v1",
    "no-scheme": "localhost:11434",
}
# A refused URL carrying a token that must not be echoed in the error.
SECRET_URL = "http://user:pass-7731@private-host-7731.example.com/v1"


@pytest.mark.parametrize("url", ACCEPTED_BASE_URLS.values(), ids=ACCEPTED_BASE_URLS.keys())
def test_check_base_url_accepts_loopback_docker_host_and_https(url: str) -> None:
    from agent.config import check_base_url

    assert check_base_url(url) == url


@pytest.mark.parametrize("value", [None, ""], ids=["none", "empty"])
def test_check_base_url_treats_empty_as_unset(value: str | None) -> None:
    from agent.config import check_base_url

    assert check_base_url(value) is None


@pytest.mark.parametrize("url", REFUSED_BASE_URLS.values(), ids=REFUSED_BASE_URLS.keys())
def test_check_base_url_refuses_remote_http_other_schemes_and_no_scheme(url: str) -> None:
    from agent.config import check_base_url

    with pytest.raises(ConfigError) as raised:
        check_base_url(url)

    assert "OPENAI_BASE_URL" in str(raised.value)


def test_check_base_url_never_echoes_the_refused_value() -> None:
    from agent.config import check_base_url

    with pytest.raises(ConfigError) as raised:
        check_base_url(SECRET_URL)

    assert "7731" not in str(raised.value)
    assert "private-host" not in str(raised.value)


@pytest.mark.parametrize("url", REFUSED_BASE_URLS.values(), ids=REFUSED_BASE_URLS.keys())
def test_load_settings_refuses_a_remote_http_base_url(
    clean_env: pytest.MonkeyPatch, url: str
) -> None:
    clean_env.setenv("OPENAI_BASE_URL", url)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "OPENAI_BASE_URL" in str(raised.value)
    assert url not in str(raised.value)


@pytest.mark.parametrize("url", ACCEPTED_BASE_URLS.values(), ids=ACCEPTED_BASE_URLS.keys())
def test_load_settings_accepts_a_local_or_https_base_url(
    clean_env: pytest.MonkeyPatch, url: str
) -> None:
    clean_env.setenv("OPENAI_BASE_URL", url)

    assert load_settings().openai_base_url == url


# The web UI's origin (feature 07): read from WEB_ORIGIN, checked, unset by default

WEB_ORIGIN = "http://localhost:5173"


def test_web_origin_defaults_to_unset(clean_env: pytest.MonkeyPatch) -> None:
    assert load_settings().web_origin is None


def test_web_origin_is_read_from_the_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("WEB_ORIGIN", WEB_ORIGIN)

    assert load_settings().web_origin == WEB_ORIGIN


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
def test_an_empty_web_origin_counts_as_unset(clean_env: pytest.MonkeyPatch, value: str) -> None:
    clean_env.setenv("WEB_ORIGIN", value)

    assert load_settings().web_origin is None


@pytest.mark.parametrize(
    "value",
    ["*", "http://a.example,http://b.example", "localhost:5173", "http://pw-6612@host.example"],
    ids=["wildcard", "comma-list", "no-scheme", "userinfo"],
)
def test_an_invalid_web_origin_refuses_to_start_without_echoing_it(
    clean_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_env.setenv("WEB_ORIGIN", value)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "WEB_ORIGIN" in str(raised.value)
    assert "6612" not in str(raised.value)


# The daily spending limit (feature 08): DAILY_COST_LIMIT_USD, unset by default

# A refused value carrying a token that must not be echoed in the error.
SECRET_LIMIT = "-5521.25"


def check_daily_cost_limit(value: str | None) -> float | None:
    from agent.config import check_daily_cost_limit

    return check_daily_cost_limit(value)


def test_daily_cost_limit_defaults_to_unset(clean_env: pytest.MonkeyPatch) -> None:
    assert load_settings().daily_cost_limit_usd is None


@pytest.mark.parametrize("value", [None, "", "   "], ids=["none", "empty", "blank"])
def test_check_daily_cost_limit_treats_unset_or_blank_as_no_limit(value: str | None) -> None:
    assert check_daily_cost_limit(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1.50", 1.5), ("0", 0.0), ("1", 1.0), ("0.01", 0.01)],
    ids=["dollars-and-cents", "zero", "whole", "one-cent"],
)
def test_check_daily_cost_limit_accepts_zero_or_more_dollars(value: str, expected: float) -> None:
    assert check_daily_cost_limit(value) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    ["-1", "-0.01", "nan", "inf", "-inf", "1e400", "abc", "$1", "1,50"],
    ids=[
        "negative",
        "negative-cent",
        "nan",
        "inf",
        "minus-inf",
        "overflows-to-inf",
        "word",
        "currency-sign",
        "comma",
    ],
)
def test_check_daily_cost_limit_refuses_anything_but_a_finite_amount_of_zero_or_more(
    value: str,
) -> None:
    with pytest.raises(ConfigError) as raised:
        check_daily_cost_limit(value)

    assert "DAILY_COST_LIMIT_USD" in str(raised.value)


def test_check_daily_cost_limit_never_echoes_the_refused_value() -> None:
    with pytest.raises(ConfigError) as raised:
        check_daily_cost_limit(SECRET_LIMIT)

    assert "5521" not in str(raised.value)


def test_daily_cost_limit_is_read_from_the_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("DAILY_COST_LIMIT_USD", "1.50")

    assert load_settings().daily_cost_limit_usd == pytest.approx(1.5)


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
def test_an_empty_daily_cost_limit_counts_as_unset(
    clean_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_env.setenv("DAILY_COST_LIMIT_USD", value)

    assert load_settings().daily_cost_limit_usd is None


def test_an_invalid_daily_cost_limit_refuses_to_start_without_echoing_it(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DAILY_COST_LIMIT_USD", SECRET_LIMIT)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "DAILY_COST_LIMIT_USD" in str(raised.value)
    assert "5521" not in str(raised.value)


# With a limit set, the service must be able to price both of its models

PRICED_AGENT_MODEL = "gpt-6-luna"
PRICED_EMBEDDING_MODEL = "text-embedding-3-small"


def _limited_settings(agent_model: str, embedding_model: str, limit: float | None) -> AgentSettings:
    return dataclasses.replace(
        _settings(agent_model=agent_model),
        embedding_model=embedding_model,
        daily_cost_limit_usd=limit,
    )


@pytest.mark.parametrize(
    ("agent_model", "embedding_model"),
    [
        ("unpriced-agent-model", PRICED_EMBEDDING_MODEL),
        (PRICED_AGENT_MODEL, "unpriced-embedding-model"),
        ("unpriced-agent-model", "unpriced-embedding-model"),
    ],
    ids=["agent-model", "embedding-model", "both"],
)
def test_a_limit_with_an_unpriced_model_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch, agent_model: str, embedding_model: str
) -> None:
    import agent.service

    _record_clients(monkeypatch)

    with pytest.raises(ConfigError) as raised:
        agent.service.build_service(_limited_settings(agent_model, embedding_model, 1.0))

    assert "DAILY_COST_LIMIT_USD" in str(raised.value)


def test_a_limit_with_both_models_priced_builds_a_guarded_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent.service

    _record_clients(monkeypatch)

    service = agent.service.build_service(
        _limited_settings(PRICED_AGENT_MODEL, PRICED_EMBEDDING_MODEL, 1.0)
    )

    assert service.spending is not None
    assert service.spending.limit_usd == pytest.approx(1.0)
    assert PRICED_AGENT_MODEL in service.spending.prices
    assert PRICED_EMBEDDING_MODEL in service.spending.prices


def test_without_a_limit_unpriced_models_still_start(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.service

    _record_clients(monkeypatch)

    service = agent.service.build_service(
        _limited_settings("unpriced-agent-model", "unpriced-embedding-model", None)
    )

    assert service.spending is None


# The message rate limit (feature 08): MESSAGE_RATE_LIMIT_PER_MINUTE, unset by default

SECRET_RATE = "5521x"


def check_rate_limit(value: str | None) -> int | None:
    from agent.config import check_rate_limit

    return check_rate_limit(value)


def test_rate_limit_defaults_to_unset(clean_env: pytest.MonkeyPatch) -> None:
    assert load_settings().message_rate_limit_per_minute is None


@pytest.mark.parametrize("value", [None, "", "   "], ids=["none", "empty", "blank"])
def test_check_rate_limit_treats_unset_or_blank_as_no_limit(value: str | None) -> None:
    assert check_rate_limit(value) is None


@pytest.mark.parametrize(
    ("value", "expected"), [("10", 10), ("1", 1), ("10000", 10_000)], ids=["ten", "one", "most"]
)
def test_check_rate_limit_accepts_a_whole_number_from_1_to_10000(value: str, expected: int) -> None:
    assert check_rate_limit(value) == expected


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "1.5", "abc", "10001", "1e3", "ten"],
    ids=["zero", "negative", "fraction", "word", "too-many", "exponent", "spelled-out"],
)
def test_check_rate_limit_refuses_anything_else(value: str) -> None:
    with pytest.raises(ConfigError) as raised:
        check_rate_limit(value)

    assert "MESSAGE_RATE_LIMIT_PER_MINUTE" in str(raised.value)


def test_check_rate_limit_never_echoes_the_refused_value() -> None:
    with pytest.raises(ConfigError) as raised:
        check_rate_limit(SECRET_RATE)

    assert "5521" not in str(raised.value)


def test_rate_limit_is_read_from_the_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MESSAGE_RATE_LIMIT_PER_MINUTE", "10")

    assert load_settings().message_rate_limit_per_minute == 10


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
def test_an_empty_rate_limit_counts_as_unset(clean_env: pytest.MonkeyPatch, value: str) -> None:
    clean_env.setenv("MESSAGE_RATE_LIMIT_PER_MINUTE", value)

    assert load_settings().message_rate_limit_per_minute is None


def test_an_invalid_rate_limit_refuses_to_start_without_echoing_it(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MESSAGE_RATE_LIMIT_PER_MINUTE", SECRET_RATE)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "MESSAGE_RATE_LIMIT_PER_MINUTE" in str(raised.value)
    assert "5521" not in str(raised.value)


# The model's context size (feature 16): MODEL_CONTEXT_TOKENS, 4096 by default, 0 for off

LOCAL_CONTEXT_TOKENS = 4096
SECRET_CONTEXT = "5521x"


def check_context_tokens(value: str | None) -> int:
    from agent.config import check_context_tokens

    return check_context_tokens(value)


def test_context_tokens_default_to_the_local_models_4096(clean_env: pytest.MonkeyPatch) -> None:
    from agent.config import DEFAULT_MODEL_CONTEXT_TOKENS

    assert DEFAULT_MODEL_CONTEXT_TOKENS == LOCAL_CONTEXT_TOKENS
    assert load_settings().model_context_tokens == LOCAL_CONTEXT_TOKENS
    assert _settings().model_context_tokens == LOCAL_CONTEXT_TOKENS


@pytest.mark.parametrize("value", [None, "", "   "], ids=["none", "empty", "blank"])
def test_check_context_tokens_treats_unset_or_blank_as_the_default(value: str | None) -> None:
    assert check_context_tokens(value) == LOCAL_CONTEXT_TOKENS


@pytest.mark.parametrize(
    ("value", "expected"),
    [("0", 0), ("1024", 1024), ("8192", 8192), ("10000000", 10_000_000)],
    ids=["off", "least", "larger", "most"],
)
def test_check_context_tokens_accepts_zero_or_a_whole_number_from_1024_to_10_million(
    value: str, expected: int
) -> None:
    assert check_context_tokens(value) == expected


@pytest.mark.parametrize(
    "value",
    ["-1", "4k", "1.5", "100", "1023", "10000001", "99999999", "abc", "4096 tokens"],
    ids=[
        "negative",
        "suffix",
        "fraction",
        "too-small",
        "just-below",
        "just-above",
        "too-large",
        "word",
        "with-unit",
    ],
)
def test_check_context_tokens_refuses_anything_else(value: str) -> None:
    with pytest.raises(ConfigError) as raised:
        check_context_tokens(value)

    assert "MODEL_CONTEXT_TOKENS" in str(raised.value)


def test_check_context_tokens_never_echoes_the_refused_value() -> None:
    with pytest.raises(ConfigError) as raised:
        check_context_tokens(SECRET_CONTEXT)

    assert "5521" not in str(raised.value)


@pytest.mark.parametrize(("value", "expected"), [("8192", 8192), ("0", 0)], ids=["8192", "off"])
def test_context_tokens_are_read_from_the_environment(
    clean_env: pytest.MonkeyPatch, value: str, expected: int
) -> None:
    clean_env.setenv("MODEL_CONTEXT_TOKENS", value)

    assert load_settings().model_context_tokens == expected


def test_an_empty_context_tokens_setting_counts_as_the_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_CONTEXT_TOKENS", "")

    assert load_settings().model_context_tokens == LOCAL_CONTEXT_TOKENS


def test_an_invalid_context_tokens_setting_refuses_to_start_without_echoing_it(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_CONTEXT_TOKENS", SECRET_CONTEXT)

    with pytest.raises(ConfigError) as raised:
        load_settings()

    assert "MODEL_CONTEXT_TOKENS" in str(raised.value)
    assert "5521" not in str(raised.value)


@pytest.mark.parametrize("tokens", [0, 4096, 8192])
def test_the_service_is_built_with_the_context_size_setting(
    monkeypatch: pytest.MonkeyPatch, tokens: int
) -> None:
    import agent.service

    _record_clients(monkeypatch)
    settings = dataclasses.replace(_settings(), model_context_tokens=tokens)

    service = agent.service.build_service(settings)

    assert service.context_tokens == tokens


def test_a_service_built_without_the_setting_does_not_trim() -> None:
    from agent.service import AgentService

    [field] = [f for f in dataclasses.fields(AgentService) if f.name == "context_tokens"]

    assert field.default == 0
