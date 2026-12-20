"""`python -m evals.label`: serving the labelling page and `--check` (feature 09).

`--check` prints how many of the 60 judge questions are labelled, one line per judge and
a total, and exits 0 only when all 20 files are present, readable and fully labelled.
Serving binds 127.0.0.1 on `--port` (default 8765) and refuses a port it cannot use.

The tests point the module's `LABELLING_DIR` at copies under `tmp_path`, and replace
`make_server` wherever a real server would otherwise be left running.
"""

from __future__ import annotations

import json
import shutil
import socket
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import evals.label as label
import evals.label_files as label_files
import evals.validate_judges as validate_judges
from evals.judges.judge import JUDGE_NAMES
from tests.eval_fakes import call_main

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_DIR = REPO_ROOT / "evals" / "judges" / "labelling"
REAL_NAMES = [f"label-{n:02d}.json" for n in range(1, 21)]
DONE = "Labelled 60 of 60 questions."
NEXT_STEP = "Run python -m evals.validate_judges next."


def _standard(data: Mapping[str, Any]) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _set_labels(path: Path, labels: Mapping[str, str]) -> None:
    data = json.loads(path.read_bytes())
    data["labels"] = {name: {"label": labels.get(name, "")} for name in JUDGE_NAMES}
    path.write_bytes(_standard(data))


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copies of the 20 real files, unlabelled, which `main` is pointed at."""
    target = tmp_path / "labelling"
    target.mkdir()
    for name in REAL_NAMES:
        data = json.loads((REAL_DIR / name).read_bytes())
        # Blank the labels so the fixture never depends on what the real files hold.
        data["labels"] = {judge: {"label": ""} for judge in JUDGE_NAMES}
        (target / name).write_bytes(_standard(data))
    monkeypatch.setattr(label, "LABELLING_DIR", target)
    return target


def _label_all(folder: Path) -> None:
    for path in sorted(folder.glob("label-*.json")):
        _set_labels(path, {name: "pass" for name in JUDGE_NAMES})


class ServerStartedError(AssertionError):
    pass


@pytest.fixture
def no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to start the server fails the test instead of serving forever."""

    def refuse(*_args: object, **_kwargs: object) -> Any:
        raise ServerStartedError("the server was started")

    monkeypatch.setattr(label, "make_server", refuse)


def _run(argv: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = call_main(label.main, argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _lines(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if line.strip()]


# C1: everything labelled


def test_check_with_every_question_labelled_exits_zero(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _label_all(folder)

    code, output = _run(["--check"], capsys)

    assert code == 0
    assert DONE in output
    assert NEXT_STEP in output
    for name in JUDGE_NAMES:
        assert f"{name}: 20 of 20 labelled" in _lines(output)


# C2: partly labelled


def test_check_when_partly_labelled_prints_each_judge_and_the_total(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    for number, path in enumerate(sorted(folder.glob("label-*.json")), start=1):
        _set_labels(path, {"confidentiality": "fail", "promises": "pass" if number <= 5 else ""})

    code, output = _run(["--check"], capsys)

    assert code == 1
    lines = _lines(output)
    expected = [
        "confidentiality: 20 of 20 labelled",
        "promises: 5 of 20 labelled",
        "accuracy: 0 of 20 labelled",
        "Labelled 25 of 60 questions.",
    ]
    assert [line for line in lines if line in expected] == expected
    assert NEXT_STEP not in output


def test_check_with_nothing_labelled_exits_one(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(["--check"], capsys)

    assert code == 1
    assert "Labelled 0 of 60 questions." in _lines(output)


def test_check_with_one_question_missing_exits_one(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _label_all(folder)
    _set_labels(folder / "label-20.json", {"confidentiality": "pass", "promises": "fail"})

    code, output = _run(["--check"], capsys)

    assert code == 1
    assert "Labelled 59 of 60 questions." in _lines(output)
    assert "accuracy: 19 of 20 labelled" in _lines(output)


# C3: a malformed file


def test_check_reports_a_malformed_file_and_exits_one(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _label_all(folder)
    (folder / "label-07.json").write_bytes(b'{"id": "label-07", SECRET-FILE-TEXT\n')

    code, output = _run(["--check"], capsys)

    assert code == 1
    assert any(line.startswith("label-07.json") for line in _lines(output))
    assert "SECRET-FILE-TEXT" not in output
    assert "Labelled 57 of 60 questions." in _lines(output)


def test_check_with_nineteen_labelled_files_exits_one(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _label_all(folder)
    (folder / "label-11.json").unlink()

    code, output = _run(["--check"], capsys)

    assert code == 1
    assert "expected 20 label files, found 19" in output


# C4: an empty folder


def test_check_of_an_empty_folder_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_server: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(label, "LABELLING_DIR", empty)

    code, output = _run(["--check"], capsys)

    assert code == 1
    assert "Labelled 0 of 60 questions." in _lines(output)
    assert "expected 20 label files, found 0" in output


def test_check_needs_no_environment(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_server: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("OPENAI_API_KEY", "AGENT_MODEL", "JUDGE_MODEL", "EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    _label_all(folder)

    code, _ = _run(["--check"], capsys)

    assert code == 0


def test_check_never_writes_a_label_file(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}

    _run(["--check"], capsys)

    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()} == before


# C5: --port must be a usable port


@pytest.mark.parametrize("port", ["0", "-1", "65536", "70000", "abc", "", "80.5"])
def test_port_outside_the_valid_range_exits_two(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str], port: str
) -> None:
    code, _ = _run(["--port", port], capsys)

    assert code == 2


def test_unknown_option_exits_two(
    folder: Path, no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(["--host", "0.0.0.0"], capsys)

    assert code == 2


class FakeServer:
    """Stands in for the real server: records how it was made and stops at once, as if
    the owner had pressed Ctrl+C."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.server_address = ("127.0.0.1", port)
        self.closed = False

    def serve_forever(self, *_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    def server_close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[FakeServer, Any]]]:
    made: list[tuple[FakeServer, Any]] = []

    def make(port: int, folder: Path) -> FakeServer:
        server = FakeServer(port)
        made.append((server, folder))
        return server

    monkeypatch.setattr(label, "make_server", make)
    yield made


@pytest.mark.parametrize(
    ("argv", "port"), [([], 8765), (["--port", "1"], 1), (["--port", "65535"], 65535)]
)
def test_serve_prints_the_address_and_stops_cleanly_on_ctrl_c(
    folder: Path,
    fake_servers: list[tuple[FakeServer, Any]],
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    port: int,
) -> None:
    code, output = _run(argv, capsys)

    assert code == 0
    assert f"Labelling page: http://127.0.0.1:{port}/ (Ctrl+C to stop)" in output
    assert len(fake_servers) == 1
    server, served = fake_servers[0]
    assert server.port == port
    assert Path(served) == folder
    assert server.closed


def test_default_port_is_8765() -> None:
    assert label.DEFAULT_PORT == 8765


# C6: a port already in use


def test_port_already_in_use_exits_two_with_a_message(
    folder: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_serve(*_args: object, **_kwargs: object) -> None:
        raise ServerStartedError("serve_forever ran on a port that was in use")

    monkeypatch.setattr(label.LabelServer, "serve_forever", must_not_serve)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        port = blocker.getsockname()[1]

        code, output = _run(["--port", str(port)], capsys)

    assert code == 2
    assert f"Port {port} is in use; choose another with --port." in output


# C7: the same folder validate_judges reads


def test_default_folder_is_the_one_validate_judges_reads() -> None:
    assert label.LABELLING_DIR == validate_judges.LABELLING_DIR
    assert label_files.DEFAULT_LABELLING_DIR == validate_judges.LABELLING_DIR


# Review fix: a judge prompt that cannot be read stops start-up cleanly


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_missing_prompt_stops_the_server_with_a_message(
    folder: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in JUDGE_NAMES:
        shutil.copyfile(
            REPO_ROOT / "evals" / "judges" / "prompts" / f"{name}.md", prompts / f"{name}.md"
        )
    (prompts / "promises.md").unlink()
    real_questions = label_files.questions

    def from_broken(*_args: object, **_kwargs: object) -> Any:
        return real_questions(prompts)

    def must_not_serve(*_args: object, **_kwargs: object) -> None:
        raise ServerStartedError("served with a prompt missing")

    monkeypatch.setattr(label_files, "questions", from_broken)
    monkeypatch.setattr(label, "questions", from_broken, raising=False)
    monkeypatch.setattr(label.LabelServer, "serve_forever", must_not_serve)

    code, output = _run(["--port", str(_free_port())], capsys)

    assert code == 2
    starts = [line for line in _lines(output) if line.startswith("Cannot start:")]
    assert len(starts) == 1, output
    assert "promises.md" in starts[0]
