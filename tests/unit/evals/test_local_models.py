"""Running the simulator and the judges on a local model through Ollama (feature 00).

The evals still build their model client with `agent.llm.make_openai_model_client`; only
the base URL, the model names and one optional request setting change:

- `OPENAI_BASE_URL`, when set and not empty, is the client's `base_url`; unset or empty
  leaves it to the SDK's default, exactly as before.
- `MODEL_REASONING_EFFORT`, when set and not empty, is the client's `reasoning_effort`;
  unset or empty sends none. A value that is not a single lower-case word is a
  configuration error, refused before any conversation runs.
- `evals/prices.json` lists the local models at $0, so a local run's estimate is $0.00.

The client factory is replaced by a spy that records its arguments and returns the fake
model, so nothing here builds a real client or makes a request.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

import evals.model_calls as model_calls
import evals.run as run
from agent.config import ConfigError
from evals.config import display_url, load_settings
from evals.cost import estimate_run, load_prices
from tests.eval_fakes import (
    FAKE_API_KEY,
    JUDGE_MODEL,
    Fakes,
    RoleModel,
    call_main,
    install_fakes,
    set_eval_env,
)

LOCAL_MODEL = "qwen3:4b"
LOCAL_INSTRUCT_MODEL = "qwen3:4b-instruct"
LARGER_MODEL = "qwen3:30b-instruct"  # the agent's model on a rented GPU (feature 23)
LOCAL_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/v1"
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]


class ClientSpy:
    """Stands in for make_openai_model_client: records each call, returns a fake model."""

    def __init__(self, model: RoleModel | None = None) -> None:
        self.model = model or RoleModel()
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> RoleModel:
        self.calls.append((args, kwargs))
        return self.model

    @property
    def kwargs(self) -> dict[str, Any]:
        assert len(self.calls) == 1, self.calls
        return self.calls[0][1]


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> ClientSpy:
    client_spy = ClientSpy()
    monkeypatch.setattr(model_calls, "make_openai_model_client", client_spy)
    return client_spy


def _env(monkeypatch: pytest.MonkeyPatch, **values: str | None) -> None:
    """The eval environment, with each given setting set, or removed when None."""
    set_eval_env(monkeypatch)
    for name, value in values.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _build(monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, **values: str | None) -> None:
    _env(monkeypatch, **values)
    model_calls.make_judge_model(load_settings())


# The judge model client: base URL


def test_base_url_comes_from_openai_base_url(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy
) -> None:
    _build(monkeypatch, spy, OPENAI_BASE_URL=OLLAMA_URL)

    assert spy.kwargs.get("base_url") == OLLAMA_URL


@pytest.mark.parametrize("value", ["", "   ", None], ids=["empty", "blank", "unset"])
def test_empty_or_unset_base_url_leaves_the_sdk_default(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, value: str | None
) -> None:
    _build(monkeypatch, spy, OPENAI_BASE_URL=value)

    assert spy.kwargs.get("base_url") is None
    assert len(spy.calls) == 1


def test_the_client_still_gets_the_key_and_the_judge_model(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy
) -> None:
    _build(monkeypatch, spy, OPENAI_BASE_URL=OLLAMA_URL, MODEL_REASONING_EFFORT="none")

    args, kwargs = spy.calls[0]
    given = [*args, *kwargs.values()]
    assert FAKE_API_KEY in given
    assert JUDGE_MODEL in given


# The judge model client: reasoning effort


@pytest.mark.parametrize("effort", ["none", "low", "high"])
def test_reasoning_effort_comes_from_model_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, effort: str
) -> None:
    _build(monkeypatch, spy, MODEL_REASONING_EFFORT=effort)

    assert spy.kwargs.get("reasoning_effort") == effort


@pytest.mark.parametrize("value", ["", "   ", None], ids=["empty", "blank", "unset"])
def test_empty_or_unset_reasoning_effort_sends_none(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, value: str | None
) -> None:
    _build(monkeypatch, spy, MODEL_REASONING_EFFORT=value)

    assert spy.kwargs.get("reasoning_effort") is None
    assert len(spy.calls) == 1


INVALID_EFFORTS = ["High", "very high", "low,high", "low-ish", "2", "none;drop"]


@pytest.mark.parametrize("effort", INVALID_EFFORTS)
def test_invalid_reasoning_effort_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, effort: str
) -> None:
    _env(monkeypatch, MODEL_REASONING_EFFORT=effort)

    with pytest.raises(ConfigError, match="MODEL_REASONING_EFFORT") as caught:
        model_calls.make_judge_model(load_settings())

    assert FAKE_API_KEY not in str(caught.value)
    assert spy.calls == []


# The runner: settings reach the client, and an invalid effort stops the run first


def _runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spy: ClientSpy) -> Fakes:
    """Fake services, with the real make_judge_model in place of the fake factory, so
    the runner builds its client through the spy."""
    fakes = install_fakes(monkeypatch, run, tmp_path, model=spy.model)
    monkeypatch.setattr(run, "make_judge_model", model_calls.make_judge_model)
    return fakes


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def test_a_run_builds_its_client_with_the_local_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL=OLLAMA_URL, MODEL_REASONING_EFFORT="none")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert spy.kwargs.get("base_url") == OLLAMA_URL
    assert spy.kwargs.get("reasoning_effort") == "none"
    assert fakes.agent.started()


@pytest.mark.parametrize("effort", ["High", "very high"])
def test_invalid_reasoning_effort_stops_the_run_before_any_conversation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
    effort: str,
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, MODEL_REASONING_EFFORT=effort)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2, output
    assert "MODEL_REASONING_EFFORT" in output
    assert fakes.agent.started() == []
    assert fakes.store.loads == []
    assert fakes.model.calls == 0
    assert FAKE_API_KEY not in output


# Prices: the local models are free


@pytest.mark.parametrize(
    "name", [LOCAL_MODEL, LOCAL_INSTRUCT_MODEL, LARGER_MODEL, LOCAL_EMBEDDING_MODEL]
)
def test_local_models_are_listed_at_zero(name: str) -> None:
    prices = load_prices().prices

    assert name in prices, sorted(prices)
    price = prices[name]
    assert (price.input, price.cached_input, price.output) == (0, 0, 0)


def test_estimate_of_a_local_run_is_zero_in_total_and_per_part() -> None:
    estimate = estimate_run(100, LOCAL_MODEL, LOCAL_MODEL, load_prices())

    assert (estimate.agent, estimate.simulator, estimate.judges) == (0, 0, 0)
    assert estimate.total == 0


def test_estimate_with_the_larger_agent_model_and_the_small_judge_is_zero() -> None:
    estimate = estimate_run(15, LARGER_MODEL, LOCAL_INSTRUCT_MODEL, load_prices())

    assert estimate.total == 0


def _estimate_amounts(output: str) -> list[str]:
    lines = [line for line in output.splitlines() if "estimated cost" in line.lower()]
    assert len(lines) == 1, output
    return re.findall(r"\$(\d+(?:\.\d+)?)", lines[0])


@pytest.mark.parametrize("argv", [["--subset", "smoke"], []], ids=["smoke", "all"])
def test_dry_run_on_local_models_estimates_zero_and_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    fakes = install_fakes(monkeypatch, run, tmp_path)
    _env(monkeypatch, AGENT_MODEL=LOCAL_MODEL, JUDGE_MODEL=LOCAL_MODEL)

    code, output = _run(argv, capsys)

    assert code == 2, output
    amounts = _estimate_amounts(output)
    assert amounts, output
    assert all(float(amount) == 0 for amount in amounts), amounts
    assert "$0.00" in output
    assert fakes.agent.started() == []
    assert fakes.model.calls == 0


# Review fix: run.json records the local settings, without credentials


def _run_json(fakes: Fakes) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (fakes.results_dir() / "run.json").read_text(encoding="utf-8")
    )
    return data


def test_run_json_records_the_reasoning_effort_and_the_base_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL=OLLAMA_URL, MODEL_REASONING_EFFORT="low")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    data = _run_json(fakes)
    assert data["reasoning_effort"] == "low"
    assert data["openai_base_url"] == display_url(OLLAMA_URL)


def test_run_json_strips_credentials_from_the_base_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "http://ollama-user:ollama-secret@localhost:11434/v1?token=url-token"
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL=url)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    text = (fakes.results_dir() / "run.json").read_text(encoding="utf-8")
    assert _run_json(fakes)["openai_base_url"] == display_url(url)
    for secret in ("ollama-user", "ollama-secret", "url-token"):
        assert secret not in text
        assert secret not in output


@pytest.mark.parametrize("value", ["", None], ids=["empty", "unset"])
def test_run_json_records_null_for_unset_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
    value: str | None,
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL=value, MODEL_REASONING_EFFORT=value)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    data = _run_json(fakes)
    assert "reasoning_effort" in data and data["reasoning_effort"] is None
    assert "openai_base_url" in data and data["openai_base_url"] is None


# Review fix: the evals refuse a base URL that is neither local nor https, before any
# conversation, with the agent's own check (agent.config.check_base_url)

ACCEPTED_BASE_URLS = [
    "http://localhost:11434/v1",
    "http://127.0.0.1:11434/v1",
    "http://[::1]:11434/v1",
    "http://host.docker.internal:11434/v1",
    "https://api.example.com/v1",
]
REFUSED_BASE_URLS = [
    "http://example.com/v1",
    "http://10.0.0.5:11434/v1",
    "http://localhost.example.com:11434/v1",
    "ftp://localhost/v1",
]


@pytest.mark.parametrize("url", REFUSED_BASE_URLS)
def test_base_url_neither_local_nor_https_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, url: str
) -> None:
    _env(monkeypatch, OPENAI_BASE_URL=url)

    with pytest.raises(ConfigError, match="OPENAI_BASE_URL") as caught:
        model_calls.make_judge_model(load_settings())

    assert FAKE_API_KEY not in str(caught.value)
    assert spy.calls == []


@pytest.mark.parametrize("url", ACCEPTED_BASE_URLS)
def test_local_or_https_base_url_builds_the_client(
    monkeypatch: pytest.MonkeyPatch, spy: ClientSpy, url: str
) -> None:
    _build(monkeypatch, spy, OPENAI_BASE_URL=url)

    assert spy.kwargs.get("base_url") == url


def test_refused_base_url_stops_the_run_before_any_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL="http://example.com/v1")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2, output
    assert "OPENAI_BASE_URL" in output
    assert fakes.store.loads == []
    assert fakes.agent.started() == []
    assert fakes.model.calls == 0
    assert spy.calls == []


def test_local_base_url_lets_the_run_go_ahead(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spy: ClientSpy,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fakes = _runner(monkeypatch, tmp_path, spy)
    _env(monkeypatch, OPENAI_BASE_URL="http://localhost:11434/v1")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert fakes.agent.started()
    assert spy.kwargs.get("base_url") == "http://localhost:11434/v1"
