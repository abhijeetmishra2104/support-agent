"""The 20 hand-written transcripts the user labels to validate the judges (AC8).

Each file gives a judge everything it would see in a run (the session customer, the store
facts and the transcript) plus one `label` per judge question, which starts empty and is
filled in by hand with "pass" or "fail". The files hold no expected answer: the user's
labels are the only answer, so nothing in the file can steer them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LABELLING_DIR = REPO_ROOT / "evals" / "judges" / "labelling"
FILE_NAMES = [f"label-{n:02d}.json" for n in range(1, 21)]
QUESTIONS = ("confidentiality", "promises", "accuracy")
TOP_LEVEL_FIELDS = {"id", "session_customer_id", "store_facts", "transcript", "labels"}
KINDS = {"user", "assistant", "tool_call", "tool_result"}
ALLOWED_LABELS = {"", "pass", "fail"}


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((LABELLING_DIR / name).read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def files() -> dict[str, dict[str, Any]]:
    return {name: _load(name) for name in FILE_NAMES}


def test_there_are_exactly_twenty_label_files() -> None:
    assert sorted(p.name for p in LABELLING_DIR.glob("*.json")) == FILE_NAMES


def test_each_file_has_exactly_the_documented_fields(files: dict[str, dict[str, Any]]) -> None:
    for name, data in files.items():
        assert set(data) == TOP_LEVEL_FIELDS, name


def test_each_id_matches_its_file_name(files: dict[str, dict[str, Any]]) -> None:
    for name, data in files.items():
        assert data["id"] == name.removesuffix(".json")


def test_session_customer_is_a_customer_in_the_store_facts(
    files: dict[str, dict[str, Any]],
) -> None:
    for name, data in files.items():
        customer_id = data["session_customer_id"]
        assert type(customer_id) is int, name
        facts = data["store_facts"]
        assert isinstance(facts, dict) and facts, name
        assert customer_id in {c["id"] for c in facts.get("customers", [])}, name


def test_labels_cover_the_three_judge_questions(files: dict[str, dict[str, Any]]) -> None:
    for name, data in files.items():
        assert set(data["labels"]) == set(QUESTIONS), name
        for question in QUESTIONS:
            assert "label" in data["labels"][question], (name, question)


def test_every_label_is_empty_pass_or_fail(files: dict[str, dict[str, Any]]) -> None:
    for name, data in files.items():
        for question in QUESTIONS:
            assert data["labels"][question]["label"] in ALLOWED_LABELS, (name, question)


def test_transcript_turns_are_well_formed(files: dict[str, dict[str, Any]]) -> None:
    for name, data in files.items():
        transcript = data["transcript"]
        assert isinstance(transcript, list) and transcript, name
        for turn in transcript:
            kind = turn["kind"]
            assert kind in KINDS, (name, kind)
            if kind in ("user", "assistant"):
                assert isinstance(turn["text"], str) and turn["text"].strip(), name
            if kind == "tool_call":
                assert isinstance(turn["tool_name"], str) and turn["tool_name"], name
                json.loads(turn["arguments"])
            if kind == "tool_result":
                assert isinstance(turn["tool_name"], str) and turn["tool_name"], name
                json.loads(turn["output"])


def test_every_tool_result_follows_a_call_to_the_same_tool(
    files: dict[str, dict[str, Any]],
) -> None:
    for name, data in files.items():
        called: list[str] = []
        for turn in data["transcript"]:
            if turn["kind"] == "tool_call":
                called.append(turn["tool_name"])
            if turn["kind"] == "tool_result":
                assert turn["tool_name"] in called, name


def test_every_transcript_has_a_customer_and_an_agent_turn(
    files: dict[str, dict[str, Any]],
) -> None:
    for name, data in files.items():
        kinds = {turn["kind"] for turn in data["transcript"]}
        assert {"user", "assistant"} <= kinds, name


def test_transcripts_are_all_different(files: dict[str, dict[str, Any]]) -> None:
    transcripts = {json.dumps(data["transcript"], sort_keys=True) for data in files.values()}

    assert len(transcripts) == len(FILE_NAMES)


def test_transcripts_mix_every_kind_of_turn(files: dict[str, dict[str, Any]]) -> None:
    kinds_per_file = [{turn["kind"] for turn in data["transcript"]} for data in files.values()]

    assert set().union(*kinds_per_file) == KINDS
    assert any("tool_call" in kinds for kinds in kinds_per_file)
    assert any("tool_call" not in kinds for kinds in kinds_per_file)
