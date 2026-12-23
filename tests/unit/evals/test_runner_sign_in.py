"""An offline run signs in as each fixture customer (feature 12, AC11).

Each fixture load gives every customer a fresh random password; the runner signs in as
the case's customers with it and hands the store client the service token from
STORE_SERVICE_TOKEN. The fake agent takes the customer from the session and the fake store
refuses data reads without the token, so a run that got either wrong would error. Neither
the passwords, the session tokens nor the service token may reach the results folder or
the terminal.
"""

from __future__ import annotations

from pathlib import Path

import httpx2
import pytest

import evals.run as run
from evals.cases import load_cases, select_cases
from tests.eval_fakes import (
    EVAL_SERVICE_TOKEN,
    SESSION_TOKEN_MARKER,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    call_main,
    install_fakes,
    set_eval_env,
)

SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "4"]
SMOKE_CASES = select_cases(load_cases(), "smoke")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    return install_fakes(monkeypatch, run, tmp_path)


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _results_text(fakes: Fakes) -> str:
    files = [path for path in fakes.results_root.rglob("*") if path.is_file()]
    assert files
    return "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in files)


def _sessions() -> int:
    """Conversations a smoke run plays: each memory case's earlier sessions count too."""
    return sum(1 + len(case.prior_sessions) for case in SMOKE_CASES)


def test_a_signed_in_run_plays_every_session_and_finishes(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert len(fakes.agent.case_conversations()) == _sessions()
    assert all("customer_id" not in body for body in fakes.agent.start_bodies)


def test_every_loaded_customer_gets_a_password(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert fakes.store.loads
    for load in fakes.store.loads:
        passwords = {c.get("password") for c in load["customers"]}
        assert len(passwords) == 1, "one password per load"
        [password] = passwords
        assert isinstance(password, str)
        assert 16 <= len(password) <= 128


def test_each_load_gets_a_fresh_password(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    _run([*SMOKE_YES, "--runs", "2"], capsys)

    assert len(fakes.store.loads) >= 2
    assert len(fakes.store.loaded_passwords()) == len(fakes.store.loads)


def test_the_runner_signs_in_only_as_customers_it_loaded(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    loaded = {c["id"] for load in fakes.store.loads for c in load["customers"]}
    session_customers = {case.customer_id for case in SMOKE_CASES}
    assert session_customers <= set(fakes.agent.logins)
    assert set(fakes.agent.logins) <= loaded
    assert fakes.agent.failed_logins == 0


def test_each_customer_is_signed_in_once_per_load(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(SMOKE_YES, capsys)

    assert fakes.agent.logins
    assert max(fakes.agent.logins_by_customer().values()) == len(fakes.store.loads)


def test_the_store_client_gets_the_service_token_from_the_environment(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert fakes.store_tokens == [EVAL_SERVICE_TOKEN]
    assert set(fakes.store.authorizations) == {f"Bearer {EVAL_SERVICE_TOKEN}"}


def test_without_a_token_the_runner_uses_the_development_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent.config import DEV_STORE_SERVICE_TOKEN

    set_eval_env(monkeypatch, STORE_SERVICE_TOKEN="")
    events = EventLog()
    store = FakeStoreServer(events, service_token=DEV_STORE_SERVICE_TOKEN)
    agent = FakeAgentServer(store, events)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert fakes.store_tokens == [DEV_STORE_SERVICE_TOKEN]


def test_a_wrong_service_token_errors_instead_of_passing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Guards the test above: a store that wants another token must not let a run through.
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events, service_token="ANOTHER-TOKEN-marker-00000000000000000")
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, events=events)

    code, output = _run(SMOKE_YES, capsys)

    assert code != 0
    assert EVAL_SERVICE_TOKEN not in output
    assert "ANOTHER-TOKEN-marker" not in output
    assert fakes.store_tokens == [EVAL_SERVICE_TOKEN]


def test_no_password_or_token_reaches_the_results_or_the_terminal(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    written = _results_text(fakes)
    passwords = fakes.store.loaded_passwords()
    assert passwords
    for secret in [*passwords, *fakes.agent.issued_tokens, EVAL_SERVICE_TOKEN]:
        assert secret not in written, "a secret reached the results folder"
        assert secret not in output, "a secret reached the terminal"
    assert SESSION_TOKEN_MARKER not in written
    assert SESSION_TOKEN_MARKER not in output


def test_an_expired_session_mid_run_is_signed_in_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)

    class ExpiringAgent(FakeAgentServer):
        """Forgets every session after each conversation ends, as an 8-hour cookie would
        expire during a long run."""

        def _end(self, conversation_id: int) -> httpx2.Response:
            response = super()._end(conversation_id)
            self.sessions.clear()
            return response

    agent = ExpiringAgent(store, events)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 0, output
    assert len(fakes.agent.case_conversations()) == _sessions()
    assert len(fakes.agent.logins) > len(set(fakes.agent.logins))
