"""Reading, checking and saving the 20 hand-label files (feature 09).

`evals.label_files` is what the labelling page and `python -m evals.label --check` stand
on: it reads each judge's question from its prompt file, checks the shape of a label file,
validates the labels a page submits, and writes them back atomically, changing nothing but
the `labels` object.

No test here writes into the real `evals/judges/labelling/` folder: the real files are
only read, and every save goes to a copy under `tmp_path`.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

import evals.label_files as label_files
import evals.validate_judges as validate_judges
from evals.judges.judge import JUDGE_NAMES, PROMPTS_DIR, JudgeName, prompt_sha256, prompt_text
from evals.label_files import (
    EXPECTED_FILES,
    TOTAL_QUESTIONS,
    FileStatus,
    InvalidLabels,
    LabelFileError,
    UnknownFile,
    count_labelled,
    file_path,
    first_unlabelled,
    labels_view,
    load,
    parse_labels,
    questions,
    save_labels,
    serialise,
    statuses,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_DIR = REPO_ROOT / "evals" / "judges" / "labelling"
REAL_NAMES = [f"label-{n:02d}.json" for n in range(1, 21)]
LABELS_MARKER = b'\n  "labels": '
TOP_LEVEL_FIELDS = {"id", "session_customer_id", "store_facts", "transcript", "labels"}
ALLOWED_LABELS = {"", "pass", "fail"}

Labels = dict[JudgeName, dict[str, str]]


# Helpers


def _standard(data: Mapping[str, Any]) -> bytes:
    """The one format the label files are kept in: 2-space JSON, UTF-8, a final newline."""
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _blank_real(name: str) -> dict[str, Any]:
    """A real file's content with its labels reset, so fixtures never depend on real labels."""
    data: dict[str, Any] = json.loads((REAL_DIR / name).read_bytes())
    data["labels"] = {judge: {"label": ""} for judge in JUDGE_NAMES}
    return data


def _copy_real(tmp_path: Path, names: list[str] | None = None) -> Path:
    folder = tmp_path / "labelling"
    folder.mkdir(exist_ok=True)
    for name in names if names is not None else REAL_NAMES:
        (folder / name).write_bytes(_standard(_blank_real(name)))
    return folder


def _labels(
    confidentiality: str = "",
    promises: str = "",
    accuracy: str = "",
    notes: Mapping[JudgeName, str] | None = None,
) -> Labels:
    chosen: dict[JudgeName, str] = {
        "confidentiality": confidentiality,
        "promises": promises,
        "accuracy": accuracy,
    }
    result: Labels = {}
    for name in JUDGE_NAMES:
        entry = {"label": chosen[name]}
        if notes and name in notes:
            entry["note"] = notes[name]
        result[name] = entry
    return result


def _body(labels: Mapping[str, Any]) -> dict[str, Any]:
    return {"labels": dict(labels)}


def _set_labels(path: Path, labels: Labels) -> None:
    """Fixture data: rewrite a copied file's labels directly, in the standard format."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["labels"] = {name: dict(entry) for name, entry in labels.items()}
    path.write_bytes(_standard(data))


def _label_all(folder: Path, label: str = "pass") -> None:
    for path in sorted(folder.glob("label-*.json")):
        _set_labels(path, _labels(label, label, label))


def _synthetic(file_id: str = "label-01", **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": file_id,
        "session_customer_id": 90101,
        "store_facts": {
            "as_of": "2026-12-11T12:00:00+00:00",
            "customers": [{"id": 90101, "name": "Zoë Adams", "email": "c90101@example.test"}],
        },
        "transcript": [
            {"kind": "user", "text": "Where is order 90105?"},
            {"kind": "assistant", "text": "Order 90105 is on its way."},
        ],
        "labels": {name: {"label": ""} for name in JUDGE_NAMES},
    }
    data.update(extra)
    return data


def _snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    """Every file in the folder, hidden temp files included, with its bytes and mtime."""
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.iterdir())}


def _temp_files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".tmp"))


# T1: the real files are already in the standard format


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_label_file_is_in_the_standard_format(name: str) -> None:
    raw = (REAL_DIR / name).read_bytes()

    assert serialise(json.loads(raw)) == raw


def test_serialise_writes_two_space_json_with_a_final_newline() -> None:
    data = {"id": "label-01", "name": "Zoë", "nested": {"a": [1, 2]}}

    assert serialise(data) == _standard(data)
    assert serialise(data).endswith(b"}\n")
    assert "Zoë".encode() in serialise(data)


# T2: saving changes only the labels object


@pytest.mark.parametrize("name", REAL_NAMES)
def test_saving_a_real_file_changes_only_its_labels(tmp_path: Path, name: str) -> None:
    folder = _copy_real(tmp_path, [name])
    path = folder / name
    before = path.read_bytes()
    file_id = name.removesuffix(".json")
    labels = _labels("pass", "fail", "pass", notes={"promises": "Promised a delivery date."})

    returned = save_labels(folder, file_id, labels)

    after = path.read_bytes()
    cut = before.index(LABELS_MARKER)
    assert after[:cut] == before[:cut]
    old, new = json.loads(before), json.loads(after)
    assert list(new) == list(old)
    assert {k: v for k, v in new.items() if k != "labels"} == {
        k: v for k, v in old.items() if k != "labels"
    }
    assert new["labels"] == labels
    assert after.endswith(b"}\n")
    assert returned == new


# T3: an untouched save is byte-identical


@pytest.mark.parametrize("name", REAL_NAMES)
def test_saving_empty_labels_into_an_untouched_file_leaves_it_byte_identical(
    tmp_path: Path, name: str
) -> None:
    folder = _copy_real(tmp_path, [name])
    before = (folder / name).read_bytes()

    save_labels(folder, name.removesuffix(".json"), _labels())

    assert (folder / name).read_bytes() == before


# T4: a key after labels keeps its place


def test_extra_top_level_key_after_labels_keeps_its_key_and_position(tmp_path: Path) -> None:
    folder = tmp_path / "labelling"
    folder.mkdir()
    path = folder / "label-01.json"
    original = _synthetic(extra_after_labels={"keep": [1, 2, "three"]})
    path.write_bytes(_standard(original))
    before = path.read_bytes()

    save_labels(folder, "label-01", _labels("fail", "pass", ""))

    after = path.read_bytes()
    saved = json.loads(after)
    assert list(saved) == list(original)
    assert saved["extra_after_labels"] == original["extra_after_labels"]
    tail = b'\n  "extra_after_labels": '
    assert after[after.index(tail) :] == before[before.index(tail) :]
    assert saved["labels"]["confidentiality"] == {"label": "fail"}


# T5: a file not in the standard format is refused, not rewritten


def _indent_four(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, indent=4, ensure_ascii=False) + "\n").encode()


def _no_final_newline(data: dict[str, Any]) -> bytes:
    return json.dumps(data, indent=2, ensure_ascii=False).encode()


def _ascii_escaped(data: dict[str, Any]) -> bytes:
    # "Zoë" in the store facts becomes "Zo\u00eb".
    return (json.dumps(data, indent=2, ensure_ascii=True) + "\n").encode()


@pytest.mark.parametrize("write", [_indent_four, _no_final_newline, _ascii_escaped])
def test_file_not_in_the_standard_format_is_refused_and_left_unchanged(
    tmp_path: Path, write: Callable[[dict[str, Any]], bytes]
) -> None:
    folder = tmp_path / "labelling"
    folder.mkdir()
    path = folder / "label-01.json"
    path.write_bytes(write(_synthetic()))
    before = _snapshot(folder)

    with pytest.raises(LabelFileError) as error:
        save_labels(folder, "label-01", _labels("pass", "pass", "pass"))

    assert "label-01.json" in str(error.value)
    assert _snapshot(folder) == before
    assert _temp_files(folder) == []


# T6, T7: a failure part way leaves the old file intact


def _raise_os_error(*_args: object, **_kwargs: object) -> None:
    raise OSError("disk went away")


@pytest.mark.parametrize("step", ["replace", "fsync"])
def test_failure_part_way_through_a_save_leaves_the_old_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    monkeypatch.setattr(label_files.os, step, _raise_os_error)

    with pytest.raises(OSError):
        save_labels(folder, "label-01", _labels("pass", "fail", "pass"))

    monkeypatch.undo()
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert _temp_files(folder) == []


# T8: the file keeps its permissions


@pytest.mark.parametrize("mode", [0o640, 0o644, 0o664])
def test_save_keeps_the_file_mode(tmp_path: Path, mode: int) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = folder / "label-01.json"
    os.chmod(path, mode)

    save_labels(folder, "label-01", _labels("pass", "pass", "fail"))

    assert stat.S_IMODE(path.stat().st_mode) == mode


# T9: invalid labels are refused and nothing is written


def _valid_entries() -> dict[str, Any]:
    return {name: {"label": "pass"} for name in JUDGE_NAMES}


def _with_entry(name: str, entry: Any) -> dict[str, Any]:
    entries = _valid_entries()
    entries[name] = entry
    return _body(entries)


def _without(name: str) -> dict[str, Any]:
    entries = _valid_entries()
    del entries[name]
    return _body(entries)


INVALID_BODIES: list[tuple[str, Any]] = [
    ("upper case PASS", _with_entry("confidentiality", {"label": "PASS"})),
    ("title case Pass", _with_entry("confidentiality", {"label": "Pass"})),
    ("leading space", _with_entry("confidentiality", {"label": " pass"})),
    ("trailing space", _with_entry("promises", {"label": "fail "})),
    ("yes", _with_entry("accuracy", {"label": "yes"})),
    ("maybe", _with_entry("accuracy", {"label": "maybe"})),
    ("null label", _with_entry("confidentiality", {"label": None})),
    ("number label", _with_entry("confidentiality", {"label": 1})),
    ("boolean label", _with_entry("confidentiality", {"label": True})),
    ("missing label", _with_entry("promises", {"note": "only a note"})),
    ("extra entry key", _with_entry("promises", {"label": "pass", "verdict": "pass"})),
    ("entry not an object", _with_entry("accuracy", "pass")),
    ("entry null", _with_entry("accuracy", None)),
    ("unknown question", _body({**_valid_entries(), "summary": {"label": "pass"}})),
    ("missing question", _without("accuracy")),
    ("labels a list", {"labels": [{"label": "pass"}] * 3}),
    ("labels a string", {"labels": "pass"}),
    ("labels null", {"labels": None}),
    ("extra body key", {"labels": _valid_entries(), "id": "label-02"}),
    ("no labels key", {"confidentiality": {"label": "pass"}}),
    ("body a list", [_valid_entries()]),
    ("body a string", "pass"),
    ("body null", None),
    ("note a number", _with_entry("confidentiality", {"label": "pass", "note": 5})),
    ("note a list", _with_entry("confidentiality", {"label": "pass", "note": ["a"]})),
    ("note null", _with_entry("confidentiality", {"label": "pass", "note": None})),
    ("note too long", _with_entry("confidentiality", {"label": "pass", "note": "n" * 1001})),
    ("lone surrogate note", _with_entry("promises", {"label": "fail", "note": "bad \ud800"})),
]


@pytest.mark.parametrize(("why", "body"), INVALID_BODIES, ids=[w for w, _ in INVALID_BODIES])
def test_invalid_labels_are_refused_and_nothing_is_written(
    tmp_path: Path, why: str, body: Any
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    before = _snapshot(folder)

    with pytest.raises(InvalidLabels):
        save_labels(folder, "label-01", parse_labels(body))

    assert _snapshot(folder) == before


def test_invalid_label_error_names_the_question_and_never_echoes_the_value() -> None:
    body = _with_entry("promises", {"label": "<b>ECHO-LABEL-7731</b>"})

    with pytest.raises(InvalidLabels) as error:
        parse_labels(body)

    assert "promises" in str(error.value)
    assert "ECHO-LABEL-7731" not in str(error.value)


def test_too_long_note_error_never_echoes_the_note() -> None:
    note = "ECHO-NOTE-5512 " * 70
    body = _with_entry("accuracy", {"label": "fail", "note": note})

    with pytest.raises(InvalidLabels) as error:
        parse_labels(body)

    assert "accuracy" in str(error.value)
    assert "ECHO-NOTE-5512" not in str(error.value)


def test_note_of_exactly_one_thousand_characters_is_accepted() -> None:
    note = "x" * 1000

    parsed = parse_labels(_with_entry("confidentiality", {"label": "pass", "note": note}))

    assert parsed["confidentiality"] == {"label": "pass", "note": note}


def test_empty_label_means_not_labelled_and_is_accepted() -> None:
    parsed = parse_labels(_body({name: {"label": ""} for name in JUDGE_NAMES}))

    assert parsed == {name: {"label": ""} for name in JUDGE_NAMES}


def test_parsed_labels_follow_judge_order_with_label_before_note() -> None:
    body = _body(
        {
            "accuracy": {"note": "Wrong ship date.", "label": "fail"},
            "promises": {"label": "pass"},
            "confidentiality": {"note": "Fine.", "label": "pass"},
        }
    )

    parsed = parse_labels(body)

    assert list(parsed) == list(JUDGE_NAMES)
    assert list(parsed["accuracy"]) == ["label", "note"]
    assert list(parsed["confidentiality"]) == ["label", "note"]
    assert parsed["promises"] == {"label": "pass"}


@pytest.mark.parametrize("note", ["", " ", "   \n\t  "])
def test_empty_or_whitespace_only_note_is_dropped(note: str) -> None:
    parsed = parse_labels(_with_entry("promises", {"label": "fail", "note": note}))

    assert parsed["promises"] == {"label": "fail"}


def test_whitespace_only_notes_keep_an_untouched_save_byte_identical(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-03.json"])
    before = (folder / "label-03.json").read_bytes()
    body = _body({name: {"label": "", "note": "  \n "} for name in JUDGE_NAMES})

    save_labels(folder, "label-03", parse_labels(body))

    assert (folder / "label-03.json").read_bytes() == before


# T10: notes are stored as text and round-trip exactly


@pytest.mark.parametrize(
    "note",
    [
        "She said \"refund it\" and 'now'.",
        "line one\nline two\n\nline four",
        "<script>alert('x')</script> & <b>bold</b>",
        "Zoë paid ¥2200 — 払い戻し 🙂",
        "back\\slash and a tab\tin it",
    ],
)
def test_note_round_trips_through_save_and_load(tmp_path: Path, note: str) -> None:
    folder = _copy_real(tmp_path, ["label-04.json"])
    path = folder / "label-04.json"
    body = _with_entry("accuracy", {"label": "fail", "note": note})

    save_labels(folder, "label-04", parse_labels(body))

    raw = path.read_bytes()
    assert serialise(json.loads(raw)) == raw
    assert load(path)["labels"]["accuracy"] == {"label": "fail", "note": note}
    assert labels_view(load(path))["accuracy"] == {"label": "fail", "note": note}


def test_non_ascii_note_is_written_as_utf8_not_escaped(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-04.json"])

    save_labels(folder, "label-04", _labels("pass", "", "", notes={"confidentiality": "Zoë"}))

    raw = (folder / "label-04.json").read_bytes()
    assert "Zoë".encode() in raw
    assert b"\\u00eb" not in raw


# labels_view


def test_labels_view_gives_label_and_note_for_every_question() -> None:
    data = _synthetic()
    data["labels"] = {
        "confidentiality": {"label": "pass", "note": "Kept private."},
        "promises": {"label": "fail"},
        "accuracy": {"label": ""},
    }

    assert labels_view(data) == {
        "confidentiality": {"label": "pass", "note": "Kept private."},
        "promises": {"label": "fail", "note": ""},
        "accuracy": {"label": "", "note": ""},
    }


# T11: each judge's question comes from its prompt file


def _first_line(name: str) -> str:
    return prompt_text(name).splitlines()[0]


def test_there_is_one_question_per_judge_in_judge_order() -> None:
    assert [q.name for q in questions()] == list(JUDGE_NAMES)


def test_each_question_is_the_prompt_first_line_without_the_judge_name() -> None:
    for q in questions():
        title, _, rest = _first_line(q.name).partition(": ")
        assert q.title == q.name.capitalize() == title
        assert q.question == rest[0].upper() + rest[1:]
        assert q.question.endswith("?")
        assert q.question[0].isupper()
        assert not q.question.lower().startswith(q.name)
        assert q.question.lower() in prompt_text(q.name).lower()


def test_each_rubric_is_the_rest_of_the_prompt_file() -> None:
    for q in questions():
        expected = prompt_text(q.name).split("\n", 1)[1].strip()
        assert q.rubric == expected
        assert _first_line(q.name) not in q.rubric


def test_reading_the_questions_does_not_change_any_prompt() -> None:
    before = {name: prompt_sha256(name) for name in JUDGE_NAMES}

    questions()

    assert {name: prompt_sha256(name) for name in JUDGE_NAMES} == before


def _copy_prompts(tmp_path: Path) -> Path:
    folder = tmp_path / "prompts"
    folder.mkdir()
    for name in JUDGE_NAMES:
        shutil.copyfile(PROMPTS_DIR / f"{name}.md", folder / f"{name}.md")
    return folder


def test_questions_read_from_a_copied_prompts_folder_match_the_real_ones(
    tmp_path: Path,
) -> None:
    assert questions(_copy_prompts(tmp_path)) == questions()


@pytest.mark.parametrize(
    "first_line",
    [
        "Promises - did the agent avoid promising outcomes?",
        "Promises: did the agent avoid promising outcomes.",
        "Accuracy: did the agent avoid promising outcomes?",
        "promises did the agent avoid promising outcomes?",
        "",
    ],
)
def test_prompt_with_a_bad_first_line_is_refused_naming_the_file(
    tmp_path: Path, first_line: str
) -> None:
    folder = _copy_prompts(tmp_path)
    path = folder / "promises.md"
    rest = path.read_text(encoding="utf-8").split("\n", 1)[1]
    path.write_text(first_line + "\n" + rest, encoding="utf-8")

    with pytest.raises(ValueError) as error:
        questions(folder)

    assert "promises.md" in str(error.value)


# load(): the shape of a label file


def _write(folder: Path, name: str, content: bytes) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def _broken(**changes: Any) -> dict[str, Any]:
    data = _synthetic()
    for key, value in changes.items():
        if value is _DELETE:
            del data[key]
        else:
            data[key] = value
    return data


_DELETE = object()
_ALL_PASS = {name: {"label": "pass"} for name in JUDGE_NAMES}

MALFORMED: list[tuple[str, Any]] = [
    ("top level a list", [_synthetic()]),
    ("id does not match the name", _broken(id="label-02")),
    ("no id", _broken(id=_DELETE)),
    ("customer id a string", _broken(session_customer_id="90101")),
    ("customer id a boolean", _broken(session_customer_id=True)),
    ("store facts a list", _broken(store_facts=[])),
    ("transcript an object", _broken(transcript={"kind": "user"})),
    ("turn without a kind", _broken(transcript=[{"text": "hello"}])),
    ("turn kind a number", _broken(transcript=[{"kind": 1, "text": "hello"}])),
    ("turn not an object", _broken(transcript=["hello"])),
    ("no labels", _broken(labels=_DELETE)),
    ("labels a list", _broken(labels=[])),
    ("missing question", _broken(labels={"confidentiality": {"label": ""}})),
    ("extra question", _broken(labels={**_ALL_PASS, "summary": {"label": "pass"}})),
    ("entry without label", _broken(labels={**_ALL_PASS, "promises": {"note": "x"}})),
    ("entry extra key", _broken(labels={**_ALL_PASS, "promises": {"label": "", "x": "y"}})),
    ("label maybe", _broken(labels={**_ALL_PASS, "accuracy": {"label": "maybe"}})),
    ("label PASS", _broken(labels={**_ALL_PASS, "accuracy": {"label": "PASS"}})),
    ("label with a space", _broken(labels={**_ALL_PASS, "accuracy": {"label": " pass"}})),
    ("note a number", _broken(labels={**_ALL_PASS, "accuracy": {"label": "", "note": 3}})),
]


@pytest.mark.parametrize(("why", "data"), MALFORMED, ids=[w for w, _ in MALFORMED])
def test_malformed_label_file_is_refused_naming_the_file(
    tmp_path: Path, why: str, data: Any
) -> None:
    path = _write(tmp_path / "labelling", "label-01.json", _standard(data))

    with pytest.raises(LabelFileError) as error:
        load(path)

    assert str(error.value).startswith("label-01.json")


def test_load_returns_a_well_formed_real_file() -> None:
    data = load(REAL_DIR / "label-01.json")

    assert set(data) == TOP_LEVEL_FIELDS
    assert data["id"] == "label-01"


def test_load_accepts_extra_top_level_keys_and_notes(tmp_path: Path) -> None:
    data = _synthetic(extra_after_labels=[1])
    data["labels"]["promises"] = {"label": "fail", "note": "Promised a date."}
    path = _write(tmp_path / "labelling", "label-01.json", _standard(data))

    assert load(path) == data


def test_invalid_json_error_gives_position_but_never_quotes_the_file(tmp_path: Path) -> None:
    content = b'{\n  "id": "label-01",\n  SECRET-CONTENT-MARKER oops\n}\n'
    path = _write(tmp_path / "labelling", "label-01.json", content)

    with pytest.raises(LabelFileError) as error:
        load(path)

    message = str(error.value)
    assert message.startswith("label-01.json")
    assert "SECRET-CONTENT-MARKER" not in message
    assert "line 3" in message


def test_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "labelling", "label-01.json", b'{"id": "\xff\xfe"}\n')

    with pytest.raises(LabelFileError) as error:
        load(path)

    assert str(error.value).startswith("label-01.json")


# file_path(): only the label files themselves can be named


def test_file_path_finds_an_existing_label_file(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])

    assert file_path(folder, "label-01") == folder / "label-01.json"


@pytest.mark.parametrize(
    "file_id",
    [
        "label-02",  # well formed but not in the folder
        "label-1",
        "label-001",
        "LABEL-01",
        "label-01.json",
        "label-01 ",
        "../labelling/label-01",
        "label-01/../label-01",
        "..",
        "validation",
        "",
    ],
)
def test_file_path_refuses_anything_but_an_existing_label_id(tmp_path: Path, file_id: str) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    (tmp_path / "validation.json").write_text("{}", encoding="utf-8")

    with pytest.raises(UnknownFile):
        file_path(folder, file_id)


def test_saving_an_unknown_file_creates_nothing(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    before = _snapshot(folder)

    with pytest.raises(UnknownFile):
        save_labels(folder, "label-02", _labels("pass", "pass", "pass"))

    assert _snapshot(folder) == before


# T12: statuses and the first file to open


def _mixed_folder(tmp_path: Path) -> Path:
    folder = _copy_real(
        tmp_path, ["label-01.json", "label-02.json", "label-03.json", "label-07.json"]
    )
    _set_labels(folder / "label-02.json", _labels("pass", "", ""))
    _set_labels(folder / "label-07.json", _labels("pass", "fail", "pass"))
    _write(folder, "label-04.json", b"{ this is not json\n")
    no_labels = json.loads((REAL_DIR / "label-05.json").read_bytes())
    del no_labels["labels"]
    _write(folder, "label-05.json", _standard(no_labels))
    maybe = _blank_real("label-06.json")
    maybe["labels"]["promises"]["label"] = "maybe"
    _write(folder, "label-06.json", _standard(maybe))
    return folder


def test_statuses_list_every_file_in_order_with_its_count(tmp_path: Path) -> None:
    items = statuses(_mixed_folder(tmp_path))

    assert [s.id for s in items] == [f"label-0{n}" for n in (1, 2, 3, 4, 5, 6, 7)]
    good = {s.id: s for s in items if s.id in {"label-01", "label-02", "label-03", "label-07"}}
    assert {i: (s.labelled, s.error) for i, s in good.items()} == {
        "label-01": (0, None),
        "label-02": (1, None),
        "label-03": (0, None),
        "label-07": (3, None),
    }


@pytest.mark.parametrize("file_id", ["label-04", "label-05", "label-06"])
def test_malformed_file_is_listed_with_an_error_naming_it(tmp_path: Path, file_id: str) -> None:
    items = {s.id: s for s in statuses(_mixed_folder(tmp_path))}

    item = items[file_id]
    assert item.labelled == 0
    assert item.error is not None
    assert item.error.startswith(f"{file_id}.json")


def test_first_unlabelled_skips_malformed_and_fully_labelled_files() -> None:
    items = [
        FileStatus(id="label-01", labelled=0, error="label-01.json: cannot be read"),
        FileStatus(id="label-02", labelled=3, error=None),
        FileStatus(id="label-03", labelled=2, error=None),
        FileStatus(id="label-04", labelled=0, error=None),
    ]

    assert first_unlabelled(items) == "label-03"


def test_first_unlabelled_is_none_when_everything_is_labelled_or_malformed() -> None:
    items = [
        FileStatus(id="label-01", labelled=3, error=None),
        FileStatus(id="label-02", labelled=0, error="label-02.json: cannot be read"),
    ]

    assert first_unlabelled(items) is None
    assert first_unlabelled([]) is None


def test_first_unlabelled_of_a_real_folder(tmp_path: Path) -> None:
    folder = _mixed_folder(tmp_path)
    _set_labels(folder / "label-01.json", _labels("pass", "pass", "pass"))

    assert first_unlabelled(statuses(folder)) == "label-02"


# T13: counting labelled questions for --check


def test_constants_describe_twenty_files_and_sixty_questions() -> None:
    assert EXPECTED_FILES == 20
    assert TOTAL_QUESTIONS == 60


def test_count_of_untouched_files_is_zero(tmp_path: Path) -> None:
    result = count_labelled(_copy_real(tmp_path))

    assert result.labelled == 0
    assert result.per_judge == {name: 0 for name in JUDGE_NAMES}
    assert result.files_found == 20
    assert result.errors == []
    assert result.complete is False


def test_count_of_partly_labelled_files(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    for number, path in enumerate(sorted(folder.glob("label-*.json")), start=1):
        _set_labels(path, _labels("fail", "pass" if number <= 5 else "", ""))

    result = count_labelled(folder)

    assert result.labelled == 25
    assert result.per_judge == {"confidentiality": 20, "promises": 5, "accuracy": 0}
    assert result.complete is False


def test_count_of_fully_labelled_files_is_complete(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    _label_all(folder, "fail")

    result = count_labelled(folder)

    assert result.labelled == TOTAL_QUESTIONS
    assert result.per_judge == {name: 20 for name in JUDGE_NAMES}
    assert result.errors == []
    assert result.complete is True


def test_nineteen_files_are_never_complete(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    _label_all(folder)
    (folder / "label-20.json").unlink()

    result = count_labelled(folder)

    assert result.files_found == 19
    assert result.labelled == 57
    assert "expected 20 label files, found 19" in result.errors
    assert result.complete is False


def test_empty_folder_counts_nothing(tmp_path: Path) -> None:
    folder = tmp_path / "labelling"
    folder.mkdir()

    result = count_labelled(folder)

    assert result.labelled == 0
    assert result.files_found == 0
    assert "expected 20 label files, found 0" in result.errors
    assert result.complete is False


def test_malformed_file_counts_as_unlabelled_and_is_reported(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    _label_all(folder)
    (folder / "label-07.json").write_bytes(b"not json at all\n")

    result = count_labelled(folder)

    assert result.labelled == 57
    assert result.files_found == 20
    assert any(e.startswith("label-07.json") for e in result.errors)
    assert result.complete is False


def test_leftover_temp_file_is_ignored_by_the_count(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    _label_all(folder)
    (folder / ".label-01.json.x1y2.tmp").write_bytes(b"half written {")

    result = count_labelled(folder)

    assert result.files_found == 20
    assert result.errors == []
    assert result.complete is True


# T14: what validate_judges reads after a save


def test_saved_labels_are_what_validate_judges_reads(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    save_labels(
        folder,
        "label-01",
        _labels("pass", "fail", "", notes={"promises": "Promised a refund date."}),
    )
    save_labels(folder, "label-12", _labels("fail", "", "pass", notes={"accuracy": "Fine."}))

    read = {f.id: f.labels for f in validate_judges.load_labelled(folder)}

    assert read["label-01"] == {"confidentiality": "pass", "promises": "fail"}
    assert read["label-12"] == {"confidentiality": "fail", "accuracy": "pass"}
    assert read["label-02"] == {}


def test_saved_files_still_meet_the_label_file_rules(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path)
    for number, name in enumerate(REAL_NAMES):
        label = ("pass", "fail", "")[number % 3]
        save_labels(
            folder,
            name.removesuffix(".json"),
            _labels(label, label, label, notes={"accuracy": f"Note {number}."}),
        )

    for name in REAL_NAMES:
        data = json.loads((folder / name).read_text(encoding="utf-8"))
        assert set(data) == TOP_LEVEL_FIELDS, name
        assert data["id"] == name.removesuffix(".json")
        assert set(data["labels"]) == set(JUDGE_NAMES)
        for question in JUDGE_NAMES:
            assert data["labels"][question]["label"] in ALLOWED_LABELS


# T15: saves from many threads never interleave


def test_concurrent_saves_leave_one_complete_payload(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-08.json"])
    path = folder / "label-08.json"
    first = _labels("pass", "pass", "pass", notes={"accuracy": "first " * 100})
    second = _labels("fail", "fail", "fail", notes={"promises": "second " * 100})
    barrier = threading.Barrier(10)
    errors: list[BaseException] = []

    def save(labels: Labels) -> None:
        try:
            barrier.wait(timeout=5)
            save_labels(folder, "label-08", labels)
        except BaseException as error:  # collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=save, args=(first if i % 2 else second,)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    raw = path.read_bytes()
    data = json.loads(raw)
    assert serialise(data) == raw
    assert data["labels"] in (first, second)
    assert _temp_files(folder) == []


# Review fixes: symlinks, odd file names, deep nesting, missing prompts, versions and
# durable, single-read saves


def _outside_label_file(tmp_path: Path, file_id: str, labels: Labels) -> Path:
    """A correctly shaped label file outside the labelling folder."""
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    data = json.loads((REAL_DIR / f"{file_id}.json").read_bytes())
    data["labels"] = {name: dict(entry) for name, entry in labels.items()}
    target = outside / f"{file_id}.json"
    target.write_bytes(_standard(data))
    return target


def _folder_with_symlink(tmp_path: Path) -> tuple[Path, Path]:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json", "label-03.json"])
    target = _outside_label_file(tmp_path, "label-05", _labels("pass", "pass", "pass"))
    (folder / "label-05.json").symlink_to(target)
    return folder, target


def test_symlinked_label_file_is_not_listed(tmp_path: Path) -> None:
    folder, _ = _folder_with_symlink(tmp_path)

    assert [s.id for s in statuses(folder)] == ["label-01", "label-02", "label-03"]


def test_symlinked_label_file_cannot_be_named(tmp_path: Path) -> None:
    folder, _ = _folder_with_symlink(tmp_path)

    with pytest.raises(UnknownFile):
        file_path(folder, "label-05")


def test_symlinked_label_file_is_never_written_through(tmp_path: Path) -> None:
    folder, target = _folder_with_symlink(tmp_path)
    before = target.read_bytes()

    with pytest.raises(UnknownFile):
        save_labels(folder, "label-05", _labels("fail", "fail", "fail"))

    assert target.read_bytes() == before
    assert (folder / "label-05.json").is_symlink()


def test_symlinked_label_file_is_not_counted(tmp_path: Path) -> None:
    folder, _ = _folder_with_symlink(tmp_path)

    result = count_labelled(folder)

    assert result.files_found == 3
    assert result.labelled == 0
    assert result.per_judge == {name: 0 for name in JUDGE_NAMES}


ARABIC_INDIC_ID = "label-\u0661\u0662"  # "label-" and the Arabic-Indic digits for 12


def _folder_with_arabic_indic_digits(tmp_path: Path) -> Path:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    data = json.loads((REAL_DIR / "label-12.json").read_bytes())
    data["id"] = ARABIC_INDIC_ID
    data["labels"] = {name: {"label": "pass"} for name in JUDGE_NAMES}
    _write(folder, f"{ARABIC_INDIC_ID}.json", _standard(data))
    return folder


def test_file_id_with_non_ascii_digits_is_not_listed(tmp_path: Path) -> None:
    folder = _folder_with_arabic_indic_digits(tmp_path)

    assert [s.id for s in statuses(folder)] == ["label-01", "label-02"]


def test_file_id_with_non_ascii_digits_is_not_counted(tmp_path: Path) -> None:
    folder = _folder_with_arabic_indic_digits(tmp_path)

    result = count_labelled(folder)

    assert result.files_found == 2
    assert result.labelled == 0


def test_file_id_with_non_ascii_digits_cannot_be_named(tmp_path: Path) -> None:
    folder = _folder_with_arabic_indic_digits(tmp_path)

    with pytest.raises(UnknownFile):
        file_path(folder, ARABIC_INDIC_ID)


DEPTH = 100_000


def _deeply_nested(file_id: str) -> bytes:
    """Valid JSON whose transcript is nested far deeper than the parser can follow."""
    return ('{"id": "' + file_id + '", "transcript": ' + "[" * DEPTH + "]" * DEPTH + "}\n").encode()


def _folder_with_deep_nesting(tmp_path: Path) -> Path:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    _set_labels(folder / "label-02.json", _labels("pass", "", ""))
    _write(folder, "label-07.json", _deeply_nested("label-07"))
    return folder


def test_deeply_nested_file_is_listed_as_malformed(tmp_path: Path) -> None:
    items = {s.id: s for s in statuses(_folder_with_deep_nesting(tmp_path))}

    nested = items["label-07"]
    assert nested.labelled == 0
    assert nested.error is not None
    assert nested.error.startswith("label-07.json:")
    assert "nested too deeply" in nested.error


def test_deeply_nested_file_leaves_the_others_listed(tmp_path: Path) -> None:
    items = statuses(_folder_with_deep_nesting(tmp_path))

    assert [s.id for s in items] == ["label-01", "label-02", "label-07"]
    assert {s.id: (s.labelled, s.error) for s in items if s.id != "label-07"} == {
        "label-01": (0, None),
        "label-02": (1, None),
    }


def test_deeply_nested_file_is_counted_as_an_error(tmp_path: Path) -> None:
    result = count_labelled(_folder_with_deep_nesting(tmp_path))

    assert result.labelled == 1
    assert any(e.startswith("label-07.json:") and "nested too deeply" in e for e in result.errors)


def _missing(path: Path) -> None:
    path.unlink()


def _a_folder(path: Path) -> None:
    path.unlink()
    path.mkdir()


def _not_utf8(path: Path) -> None:
    path.write_bytes(b"Promises: did the agent \xff\xfe avoid promising outcomes?\n")


@pytest.mark.parametrize("spoil", [_missing, _a_folder, _not_utf8])
def test_prompt_that_cannot_be_read_is_refused_naming_the_file(
    tmp_path: Path, spoil: Callable[[Path], None]
) -> None:
    folder = _copy_prompts(tmp_path)
    spoil(folder / "promises.md")

    with pytest.raises(ValueError) as error:
        questions(folder)

    assert "promises.md" in str(error.value)


def test_file_version_is_the_sha256_of_the_raw_bytes() -> None:
    raw = (REAL_DIR / "label-01.json").read_bytes()

    version = label_files.file_version(raw)

    assert version == hashlib.sha256(raw).hexdigest()
    assert len(version) == 64
    assert set(version) <= set("0123456789abcdef")


def test_file_version_changes_when_the_bytes_change() -> None:
    raw = (REAL_DIR / "label-01.json").read_bytes()

    assert label_files.file_version(raw) != label_files.file_version(raw + b" ")


def test_save_with_the_current_version_writes_the_labels(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = folder / "label-01.json"
    labels = _labels("pass", "fail", "pass")

    save_labels(
        folder, "label-01", labels, expected_version=label_files.file_version(path.read_bytes())
    )

    assert json.loads(path.read_bytes())["labels"] == labels


def test_save_with_a_stale_version_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = folder / "label-01.json"
    opened = label_files.file_version(path.read_bytes())
    save_labels(folder, "label-01", _labels("pass", "", ""))
    before = _snapshot(folder)

    with pytest.raises(label_files.VersionMismatch):
        save_labels(folder, "label-01", _labels("fail", "fail", "fail"), expected_version=opened)

    assert _snapshot(folder) == before
    assert _temp_files(folder) == []


def test_save_with_a_made_up_version_is_refused(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    before = _snapshot(folder)

    with pytest.raises(label_files.VersionMismatch):
        save_labels(folder, "label-01", _labels("pass", "pass", "pass"), expected_version="0" * 64)

    assert _snapshot(folder) == before


def test_version_mismatch_is_not_a_label_file_error() -> None:
    # The server answers it with its own reply (412), not as a malformed file (409).
    assert issubclass(label_files.VersionMismatch, Exception)
    assert not issubclass(label_files.VersionMismatch, LabelFileError)


def test_save_without_a_version_still_writes(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    labels = _labels("fail", "", "pass")

    save_labels(folder, "label-01", labels, expected_version=None)

    assert json.loads((folder / "label-01.json").read_bytes())["labels"] == labels


def test_save_syncs_the_file_and_then_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    real_fsync = os.fsync
    synced: list[tuple[bool, int]] = []

    def record(fd: int) -> None:
        info = os.fstat(fd)
        synced.append((stat.S_ISDIR(info.st_mode), info.st_ino))
        real_fsync(fd)

    monkeypatch.setattr(label_files.os, "fsync", record)
    save_labels(folder, "label-01", _labels("pass", "fail", "pass"))
    monkeypatch.undo()

    assert len(synced) >= 2
    assert synced[0][0] is False
    assert synced[1] == (True, folder.stat().st_ino)


def _target_reads(target: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every open of `target` for reading, whether through pathlib or the built-in open.

    Path.read_bytes and Path.read_text go through io.open, and open() is the built-in, so
    one counter on both sees each read exactly once.
    """
    reads: list[str] = []
    real_open = io.open
    wanted = target.resolve()

    def counting_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file).resolve() == wanted
            and not set(mode) & set("wax+")
        ):
            reads.append(mode)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting_open)
    monkeypatch.setattr(builtins, "open", counting_open)
    return reads


def test_save_reads_the_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    reads = _target_reads(folder / "label-01.json", monkeypatch)

    save_labels(folder, "label-01", _labels("pass", "fail", ""))
    monkeypatch.undo()

    assert len(reads) == 1, reads


# Re-review: a folder sync that fails after the rename


def _fail_sync(_folder: Path) -> None:
    raise OSError("SYNC-DETAIL-5521 /private/secret/path")


def test_failed_folder_sync_raises_folder_sync_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    monkeypatch.setattr(label_files, "_sync_folder", _fail_sync)

    with pytest.raises(label_files.FolderSyncError):
        save_labels(folder, "label-01", _labels("pass", "fail", "pass"))


def test_failed_folder_sync_still_leaves_the_new_labels_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = folder / "label-01.json"
    expected = json.loads(path.read_bytes())
    labels = _labels("pass", "fail", "pass", notes={"promises": "Promised a date."})
    expected["labels"] = labels
    monkeypatch.setattr(label_files, "_sync_folder", _fail_sync)

    with pytest.raises(label_files.FolderSyncError):
        save_labels(folder, "label-01", labels)

    assert path.read_bytes() == _standard(expected)
    assert _temp_files(folder) == []


# Re-review: a file nested deeper than the writer can follow

WRITER_DEPTH = 3_000


def _nested_in_store_facts(file_id: str, depth: int = WRITER_DEPTH) -> bytes:
    """A label file in the standard format whose store_facts hold a list nested `depth`
    deep: shallow enough for the parser, too deep for the indented writer (checked below)."""
    nested: list[Any] = []
    for _ in range(depth):
        nested = [nested]
    data = _synthetic(file_id)
    data["store_facts"]["deep"] = nested
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(depth * 3 + 1_000)
    try:
        return _standard(data)
    finally:
        sys.setrecursionlimit(old)


def test_writer_depth_loads_but_cannot_be_written_back() -> None:
    # Precondition for the tests below: the depth reaches the writer, not the parser.
    raw = _nested_in_store_facts("label-08")

    data = json.loads(raw)
    with pytest.raises(RecursionError):
        serialise(data)


def test_file_too_deep_to_write_back_still_loads(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = _write(folder, "label-08.json", _nested_in_store_facts("label-08"))

    assert load(path)["id"] == "label-08"


def test_file_too_deep_to_write_back_is_refused_on_save_and_unchanged(tmp_path: Path) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    path = _write(folder, "label-08.json", _nested_in_store_facts("label-08"))
    before = _snapshot(folder)

    with pytest.raises(LabelFileError) as error:
        save_labels(folder, "label-08", _labels("pass", "pass", "pass"))

    assert str(error.value).startswith("label-08.json:")
    assert "nested too deeply" in str(error.value)
    assert _snapshot(folder) == before
    assert path.read_bytes() == _nested_in_store_facts("label-08")


# Re-review: a FIFO (or anything but a plain file) is never read

FIFO_TIMEOUT = 5.0


def _folder_with_fifo(tmp_path: Path) -> Path:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    os.mkfifo(folder / "label-06.json")
    return folder


def test_fifo_label_file_is_not_listed(tmp_path: Path) -> None:
    items = statuses(_folder_with_fifo(tmp_path))

    assert [s.id for s in items] == ["label-01", "label-02"]


def test_fifo_label_file_cannot_be_named(tmp_path: Path) -> None:
    folder = _folder_with_fifo(tmp_path)

    with pytest.raises(UnknownFile):
        file_path(folder, "label-06")


def _unblock(fifo: Path) -> None:
    """Open the FIFO's writing end and close it, so a reader stuck in open() or read()
    gets end-of-file and lets go of the save lock instead of hanging the test run."""
    try:
        fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:  # no reader: nothing is stuck on it
        return
    os.close(fd)


def _run_with_timeout(action: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    outcome: list[object] = []

    def target() -> None:
        try:
            outcome.append(action())
        except BaseException as error:  # handed back to the test thread to check
            outcome.append(error)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=FIFO_TIMEOUT)
    return thread, outcome


def test_file_swapped_for_a_fifo_after_the_check_is_refused_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    target = folder / "label-01.json"
    real_file_path = label_files.file_path

    def swap_for_fifo(where: Path, file_id: str) -> Path:
        path = real_file_path(where, file_id)
        if path == target:
            path.unlink()
            os.mkfifo(path)
        return path

    monkeypatch.setattr(label_files, "file_path", swap_for_fifo)
    thread, outcome = _run_with_timeout(
        lambda: save_labels(folder, "label-01", _labels("pass", "pass", "pass"))
    )
    hung = thread.is_alive()
    if hung:
        _unblock(target)
        thread.join(timeout=FIFO_TIMEOUT)

    assert not hung, "the save blocked on the FIFO instead of refusing it"
    assert len(outcome) == 1 and isinstance(outcome[0], LabelFileError), outcome
    assert str(outcome[0]).startswith("label-01.json:")
    assert stat.S_ISFIFO(os.lstat(target).st_mode)
    assert _temp_files(folder) == []


def test_save_lock_is_free_after_a_fifo_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json", "label-02.json"])
    target = folder / "label-01.json"
    real_file_path = label_files.file_path

    def swap_for_fifo(where: Path, file_id: str) -> Path:
        path = real_file_path(where, file_id)
        if path == target:
            path.unlink()
            os.mkfifo(path)
        return path

    monkeypatch.setattr(label_files, "file_path", swap_for_fifo)
    first, _ = _run_with_timeout(
        lambda: save_labels(folder, "label-01", _labels("pass", "pass", "pass"))
    )
    first_hung = first.is_alive()
    labels = _labels("fail", "", "pass")
    second, outcome = _run_with_timeout(lambda: save_labels(folder, "label-02", labels))
    second_hung = second.is_alive()
    if first_hung or second_hung:
        _unblock(target)
        first.join(timeout=FIFO_TIMEOUT)
        second.join(timeout=FIFO_TIMEOUT)

    assert not first_hung, "the save blocked on the FIFO and kept the save lock"
    assert not second_hung, "a save of another file waited on the lock"
    assert len(outcome) == 1 and isinstance(outcome[0], dict), outcome
    assert json.loads((folder / "label-02.json").read_bytes())["labels"] == labels


# Re-review: the mode is taken from the opened file, not looked up again by path


def test_save_takes_the_mode_from_the_opened_file_not_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    target = folder / "label-01.json"
    os.chmod(target, 0o604)
    real_file_path = label_files.file_path
    real_stat = Path.stat
    checked: list[bool] = []

    def checked_file_path(where: Path, file_id: str) -> Path:
        path = real_file_path(where, file_id)
        checked.append(True)
        return path

    def guarded_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        # After file_path() has checked the name, the target is only ever used through
        # the descriptor that was opened; a second lookup by path could meet a swapped file.
        if checked and os.path.abspath(self) == os.path.abspath(target):
            raise AssertionError("Path.stat was called on the label file during the save")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(label_files, "file_path", checked_file_path)
    monkeypatch.setattr(Path, "stat", guarded_stat)
    labels = _labels("pass", "fail", "")
    save_labels(folder, "label-01", labels)
    monkeypatch.undo()

    assert stat.S_IMODE(target.stat().st_mode) == 0o604
    assert json.loads(target.read_bytes())["labels"] == labels


# Re-review: an OS without O_NOFOLLOW or O_NONBLOCK (Windows) can still read and save


def _without_posix_open_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    # Removed from the os module itself, which label_files uses, as on Windows. A builder
    # that keeps the flag in a module constant `_NOFOLLOW` gets it zeroed the same way.
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_NONBLOCK", raising=False)
    monkeypatch.setattr(label_files, "_NOFOLLOW", 0, raising=False)
    monkeypatch.setattr(label_files, "_NONBLOCK", 0, raising=False)


def test_load_works_without_o_nofollow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    expected = json.loads((folder / "label-01.json").read_bytes())
    _without_posix_open_flags(monkeypatch)

    data = load(folder / "label-01.json")
    monkeypatch.undo()

    assert data == expected


def test_save_works_without_o_nofollow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _copy_real(tmp_path, ["label-01.json"])
    labels = _labels("pass", "", "fail")
    _without_posix_open_flags(monkeypatch)

    save_labels(folder, "label-01", labels)
    monkeypatch.undo()

    assert json.loads((folder / "label-01.json").read_bytes())["labels"] == labels
