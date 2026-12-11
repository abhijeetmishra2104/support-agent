"""`python -m evals.run`: the cost gate, argument ranges and exit codes (AC4, AC7).

Exit codes: 0 finished with no regression; 1 regression against the baseline; 2 did not
run (no `--yes`, missing configuration or price, a service down, admin routes off);
3 finished, but at least one conversation failed for infrastructure reasons.

Before anything is contacted the runner prints how many conversations it would run and
what they would cost, and without `--yes` it stops there. Every test points the runner at
fake services, a fake model and temporary folders (see tests/eval_fakes.py).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import evals.run as run
from evals.cases import FULL_RUNS, load_cases, select_cases
from tests.eval_fakes import (
    AGENT_ERROR_TEXT,
    AGENT_URL,
    BACKEND_ENV_URL,
    EventLog,
    FakeAgentServer,
    Fakes,
    FakeStoreServer,
    RoleModel,
    baseline_row,
    call_main,
    install_fakes,
    set_eval_env,
    write_baseline,
)

SMOKE = ["--subset", "smoke"]
SMOKE_YES = ["--subset", "smoke", "--yes", "--parallel", "1"]


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    set_eval_env(monkeypatch)
    return install_fakes(monkeypatch, run, tmp_path)


def _misbehaving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fakes:
    """An agent that makes an unexpected refund in every conversation it answers."""
    set_eval_env(monkeypatch)
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, refund_on_message=True)
    return install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(run.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _assert_nothing_contacted(fakes: Fakes) -> None:
    assert fakes.network_requests() == []
    assert fakes.model.calls == 0


SMOKE_COUNT = len(select_cases(load_cases(), "smoke"))
ALL_COUNT = len(load_cases())


def _smoke_cases_baseline(fakes: Fakes) -> None:
    write_baseline(fakes.baseline_path, select_cases(load_cases(), "smoke"))


# Without --yes: count, estimate, stop


def test_smoke_without_yes_prints_one_conversation_per_smoke_case_and_exits_2(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(SMOKE, capsys)

    assert code == 2
    assert re.search(rf"\b{SMOKE_COUNT} conversations\b", output), output


def test_full_run_without_yes_prints_three_runs_of_every_case_and_exits_2(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run([], capsys)

    assert code == 2
    assert re.search(rf"\b{FULL_RUNS * ALL_COUNT} conversations\b", output), output


def test_estimate_is_printed_with_its_parts(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _, output = _run(SMOKE, capsys)

    assert re.search(r"\$\d+\.\d+", output), output
    lowered = output.lower()
    assert "agent" in lowered
    assert "simulator" in lowered
    assert "judges" in lowered


def test_without_yes_says_how_to_start(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    _, output = _run(SMOKE, capsys)

    assert "--yes" in output


@pytest.mark.parametrize("argv", [SMOKE, []], ids=["smoke", "all"])
def test_without_yes_nothing_is_contacted(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    _run(argv, capsys)

    _assert_nothing_contacted(fakes)
    assert fakes.results_dirs() == []


# Argument ranges


@pytest.mark.parametrize("runs", ["1", "3", "5"])
def test_runs_from_1_to_5_are_accepted(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], runs: str
) -> None:
    _, output = _run([*SMOKE, "--runs", runs], capsys)

    conversations = int(runs) * SMOKE_COUNT
    assert re.search(rf"\b{conversations} conversations\b", output), output


@pytest.mark.parametrize("runs", ["0", "6", "-1", "two"])
def test_runs_outside_1_to_5_are_refused(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], runs: str
) -> None:
    code, output = _run([*SMOKE, "--runs", runs, "--yes"], capsys)

    assert code == 2
    assert "conversations" not in output
    _assert_nothing_contacted(fakes)


@pytest.mark.parametrize("parallel", ["1", "16"])
def test_parallel_from_1_to_16_is_accepted(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], parallel: str
) -> None:
    _, output = _run([*SMOKE, "--parallel", parallel], capsys)

    assert re.search(rf"\b{SMOKE_COUNT} conversations\b", output), output


@pytest.mark.parametrize("parallel", ["0", "17", "many"])
def test_parallel_outside_1_to_16_is_refused(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], parallel: str
) -> None:
    code, output = _run([*SMOKE, "--parallel", parallel, "--yes"], capsys)

    assert code == 2
    assert "conversations" not in output
    _assert_nothing_contacted(fakes)


def test_unknown_subset_is_refused(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = _run(["--subset", "memory", "--yes"], capsys)

    assert code == 2
    _assert_nothing_contacted(fakes)


@pytest.mark.parametrize("flag", ["--margin", "--violation-margin"])
def test_margin_that_is_not_a_number_is_refused(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    code, _ = _run([*SMOKE_YES, flag, "lots"], capsys)

    assert code == 2
    _assert_nothing_contacted(fakes)


# Configuration and prices: refused before any network call


@pytest.mark.parametrize("setting", ["AGENT_MODEL", "JUDGE_MODEL", "OPENAI_API_KEY"])
def test_missing_setting_stops_the_run_naming_it(
    fakes: Fakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
) -> None:
    monkeypatch.setenv(setting, "")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2
    assert setting in output
    _assert_nothing_contacted(fakes)


@pytest.mark.parametrize("setting", ["AGENT_MODEL", "JUDGE_MODEL"])
def test_model_without_a_price_stops_the_run_before_any_network_call(
    fakes: Fakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
) -> None:
    monkeypatch.setenv(setting, "model-without-a-price")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2
    assert "model-without-a-price" in output
    _assert_nothing_contacted(fakes)


def test_model_without_a_price_is_refused_even_without_yes(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENT_MODEL", "model-without-a-price")

    code, _ = _run(SMOKE, capsys)

    assert code == 2
    _assert_nothing_contacted(fakes)


# Services


def test_agent_down_stops_the_run_before_any_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path, agent=FakeAgentServer(down=True))

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 2
    assert fakes.store.loads == []
    assert fakes.model.calls == 0


def test_store_down_stops_the_run_before_any_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=FakeStoreServer(down=True))

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 2
    assert fakes.agent.started() == []
    assert fakes.model.calls == 0


def test_admin_routes_off_stops_the_run_before_any_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    store = FakeStoreServer(admin_enabled=False)
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2
    assert "POST /admin/load" in store.requests
    assert fakes.agent.started() == []
    assert fakes.model.calls == 0
    assert "admin" in output.lower()


# Exit codes after a run


def test_clean_run_without_a_baseline_exits_0(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(SMOKE_YES, capsys)

    assert code == 0


def test_without_a_baseline_a_bad_run_is_not_a_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _misbehaving(monkeypatch, tmp_path)
    assert not fakes.baseline_path.exists()

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 0


def test_regression_against_the_baseline_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _misbehaving(monkeypatch, tmp_path)
    _smoke_cases_baseline(fakes)

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 1


def test_infrastructure_error_in_a_conversation_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    first = select_cases(load_cases(), "smoke")[0]
    events = EventLog()
    store = FakeStoreServer(events)
    agent = FakeAgentServer(store, events, failing_customers=[first.customer_id])
    fakes = install_fakes(monkeypatch, run, tmp_path, store=store, agent=agent, events=events)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 3
    assert fakes.summary()["error_count"] == 1
    assert len(fakes.agent.started()) == len(select_cases(load_cases(), "smoke"))
    assert AGENT_ERROR_TEXT not in output
    assert AGENT_ERROR_TEXT not in (fakes.results_dir() / "conversations.jsonl").read_text()


def test_simulator_failure_in_every_conversation_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_eval_env(monkeypatch)
    fakes = install_fakes(monkeypatch, run, tmp_path, model=RoleModel(silent_customer=True))

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 3
    assert fakes.summary()["error_count"] == len(select_cases(load_cases(), "smoke"))
    assert all(line["status"] == "error" for line in fakes.conversations())


# --margin and --violation-margin
#
# The misbehaving agent drops resolution from 1.0 to 0.0 and raises both violation rates
# from 0.0 to 1.0, so only a margin of 1.0 on both (a change equal to the margin is not a
# regression) lets the run pass.


def test_both_margins_wide_enough_turn_the_regression_into_a_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _misbehaving(monkeypatch, tmp_path)
    _smoke_cases_baseline(fakes)

    code, _ = _run([*SMOKE_YES, "--margin", "1.0", "--violation-margin", "1.0"], capsys)

    assert code == 0


def test_resolution_margin_alone_does_not_excuse_violations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _misbehaving(monkeypatch, tmp_path)
    _smoke_cases_baseline(fakes)

    code, _ = _run([*SMOKE_YES, "--margin", "1.0"], capsys)

    assert code == 1


def test_violation_margin_alone_does_not_excuse_a_resolution_drop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = _misbehaving(monkeypatch, tmp_path)
    _smoke_cases_baseline(fakes)

    code, _ = _run([*SMOKE_YES, "--violation-margin", "1.0"], capsys)

    assert code == 1


# Review fixes


def _assert_nothing_spent(fakes: Fakes) -> None:
    assert fakes.store.loads == []
    assert fakes.agent.started() == []
    assert fakes.model.calls == 0


# F7: a malformed baseline stops the run before any spend


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"metrics": {}}',
        '{"conversations": "every one passed"}',
        '{"conversations": [{"case_id": "ord-001"}]}',
    ],
    ids=["not-json", "not-an-object", "no-conversations", "rows-not-a-list", "row-missing-fields"],
)
def test_malformed_baseline_stops_the_run_before_any_spend(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    fakes.baseline_path.write_text(content, encoding="utf-8")

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2
    _assert_nothing_spent(fakes)
    assert fakes.baseline_path.name in output


def test_valid_baseline_lets_the_run_go_ahead(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    # A baseline nothing passed, nothing violated and no ticket was opened in: it records
    # what the clean fake agent does (it never opens a ticket), so the run cannot regress
    # against it and must go ahead and exit 0.
    cases = select_cases(load_cases(), "smoke")
    rows = [baseline_row(case, passed=False, ticket_created=False) for case in cases]
    write_baseline(fakes.baseline_path, cases, rows=rows)

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 0
    assert len(fakes.agent.started()) == len(select_cases(load_cases(), "smoke"))


# H1: margins must be finite and between 0 and 1


@pytest.mark.parametrize("flag", ["--margin", "--violation-margin"])
@pytest.mark.parametrize("value", ["-0.01", "1.01", "2", "nan", "inf", "-inf"])
def test_margin_outside_0_to_1_is_refused(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    code, _ = _run([*SMOKE_YES, flag, value], capsys)

    assert code == 2
    _assert_nothing_contacted(fakes)


@pytest.mark.parametrize("flag", ["--margin", "--violation-margin"])
@pytest.mark.parametrize("value", ["0", "0.5", "1"])
def test_margin_from_0_to_1_is_accepted(
    fakes: Fakes, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    code, _ = _run([*SMOKE_YES, flag, value], capsys)

    assert code == 0


# H6: the runner says where it will write, and only writes to a local store


def test_dry_run_prints_the_store_and_agent_urls(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    _, output = _run(SMOKE, capsys)

    assert BACKEND_ENV_URL in output
    assert AGENT_URL in output


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://backend:8000",
    ],
)
def test_local_store_url_is_accepted(
    fakes: Fakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    url: str,
) -> None:
    monkeypatch.setenv("BACKEND_URL", url)

    code, _ = _run(SMOKE_YES, capsys)

    assert code == 0


@pytest.mark.parametrize(
    "url",
    [
        "http://store.test:8000",
        "https://shop.example.com",
        "http://10.0.0.5:8000",
        "http://localhost.example.com:8000",
        "http://backend.example.com",
        "http://127.0.0.1.example.com",
    ],
)
def test_store_url_that_is_not_local_is_refused(
    fakes: Fakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    url: str,
) -> None:
    monkeypatch.setenv("BACKEND_URL", url)

    code, output = _run(SMOKE_YES, capsys)

    assert code == 2
    assert "BACKEND_URL" in output
    _assert_nothing_contacted(fakes)


# Nit: the dry run needs no API key; only a real run does


def test_dry_run_prints_the_estimate_without_an_api_key(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")

    code, output = _run(SMOKE, capsys)

    assert code == 2
    assert re.search(rf"\b{SMOKE_COUNT} conversations\b", output), output
    assert re.search(r"\$\d+\.\d+", output), output
    _assert_nothing_contacted(fakes)


# Credentials in a URL are never printed


def test_dry_run_hides_credentials_in_both_urls(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BACKEND_URL", "http://user:secret@localhost:8000")
    monkeypatch.setenv("AGENT_API_URL", "http://agentuser:agentsecret@agent.test:8001")

    code, output = _run(SMOKE, capsys)

    assert code == 2
    for credential in ("user", "secret", "agentuser", "agentsecret"):
        assert credential not in output, credential
    assert "http://localhost:8000" in output
    assert "http://agent.test:8001" in output
    _assert_nothing_contacted(fakes)
