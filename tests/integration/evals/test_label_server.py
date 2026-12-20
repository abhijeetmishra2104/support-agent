"""The labelling page's local server, over a real socket (feature 09).

`python -m evals.label` serves the page and a small JSON API on 127.0.0.1. These tests
start the real server on a free port in a background thread, pointed at copies of the
label files under `tmp_path`, and talk to it with `http.client` so they control every
header, including a missing or doubled Host or Origin.

What is checked: the Host and Origin rules, the routes and their exact response shapes,
that transcript and store text comes back as data (never rewritten), that nothing outside
the label files is ever served, and that a save is all or nothing.

No database is involved: `clean_db` below replaces the Postgres fixture that every other
integration test uses.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import evals.label as label
import evals.label_files as label_files
from evals.judges.judge import JUDGE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_DIR = REPO_ROOT / "evals" / "judges" / "labelling"
PAGE_DIR = REPO_ROOT / "evals" / "labelling_page"
TIMEOUT = 5.0

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
JSON_TYPE = "application/json; charset=utf-8"
# Text from files the server must never serve: what the judges said and run results.
MARKER = "JUDGE-VERDICT-MARKER"
REAL_COPIES = ("label-01.json", "label-02.json", "label-12.json")
HTML_FILE = "label-05"
HTML_NAME = '<img src=x onerror="alert(1)">Zoë & co'
HTML_TEXT = '<script>alert("hi")</script> Where is order 90105? </textarea><b>now</b>'
HTML_OUTPUT = json.dumps({"ok": True, "data": {"note": "<iframe src=javascript:alert(2)>"}})


@pytest.fixture
def clean_db() -> None:
    """Overrides the autouse Postgres fixture: this server touches no database."""


# Files


def _standard(data: Mapping[str, Any]) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _copy_blank(name: str, target: Path) -> None:
    """Copy a real file with its labels reset, so fixtures never depend on real labels."""
    data = json.loads((REAL_DIR / name).read_bytes())
    data["labels"] = {judge: {"label": ""} for judge in JUDGE_NAMES}
    target.write_bytes(_standard(data))


def _html_file() -> dict[str, Any]:
    return {
        "id": HTML_FILE,
        "session_customer_id": 90501,
        "store_facts": {
            "as_of": "2026-12-11T12:00:00+00:00",
            "customers": [{"id": 90501, "name": HTML_NAME, "email": "c90501@example.test"}],
            "addresses": [],
            "orders": [{"id": 90505, "customer_id": 90501, "status": "shipped"}],
            "order_items": [{"id": 1, "order_id": 90505, "name": "<u>Mug</u>", "quantity": 1}],
            "refunds": [],
            "tickets": [],
        },
        "transcript": [
            {"kind": "user", "text": HTML_TEXT},
            {"kind": "tool_call", "tool_name": "get_order", "arguments": '{"order_id": 90505}'},
            {"kind": "tool_result", "tool_name": "get_order", "output": HTML_OUTPUT},
            {"kind": "assistant", "text": "It shipped <em>yesterday</em>."},
        ],
        "labels": {name: {"label": ""} for name in JUDGE_NAMES},
    }


def _labelled(path: Path, labels: Mapping[str, str]) -> None:
    data = json.loads(path.read_bytes())
    data["labels"] = {name: {"label": labels.get(name, "")} for name in JUDGE_NAMES}
    path.write_bytes(_standard(data))


def _plant_markers(root: Path) -> None:
    """Judge output beside the labelling folder and in its parent, as in the real repo."""
    for folder in (root, root / "judges", root / "judges" / "labelling"):
        (folder / "validation.json").write_text(
            json.dumps({"judges": {"promises": {"verdict": MARKER}}}), encoding="utf-8"
        )
        results = folder / "results" / "x"
        results.mkdir(parents=True, exist_ok=True)
        (results / "conversations.jsonl").write_text(
            json.dumps({"verdicts": {"promises": MARKER}}) + "\n", encoding="utf-8"
        )


@pytest.fixture
def labelling(tmp_path: Path) -> Path:
    folder = tmp_path / "judges" / "labelling"
    folder.mkdir(parents=True)
    for name in REAL_COPIES:
        _copy_blank(name, folder / name)
    (folder / f"{HTML_FILE}.json").write_bytes(_standard(_html_file()))
    _plant_markers(tmp_path)
    return folder


# Server


@dataclass(frozen=True)
class Running:
    server: Any
    port: int
    folder: Path

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.port}"

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture
def serve() -> Iterator[Callable[[Path], Running]]:
    started: list[tuple[Any, threading.Thread]] = []

    def start(folder: Path) -> Running:
        server = label.make_server(0, folder)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        started.append((server, thread))
        return Running(server=server, port=server.server_address[1], folder=folder)

    yield start
    for server, thread in started:
        server.shutdown()
        server.server_close()
        thread.join(timeout=TIMEOUT)


@pytest.fixture
def running(serve: Callable[[Path], Running], labelling: Path) -> Running:
    return serve(labelling)


# Requests


@dataclass(frozen=True)
class Reply:
    status: int
    headers: list[tuple[str, str]]
    body: bytes

    def header(self, name: str) -> str | None:
        values = self.all(name)
        assert len(values) <= 1, f"{name} sent {len(values)} times"
        return values[0] if values else None

    def all(self, name: str) -> list[str]:
        return [value for key, value in self.headers if key.lower() == name.lower()]

    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


def request(
    run: Running,
    method: str,
    path: str,
    *,
    hosts: Sequence[str] | None = None,
    origins: Sequence[str] | None = None,
    headers: Sequence[tuple[str, str]] = (),
    body: bytes | None = None,
    content_length: bool = True,
) -> Reply:
    """One request on a fresh connection. Host and Origin are sent exactly as given: None
    sends the page's own (Origin only on a PUT), `[]` sends none, two values send the
    header twice."""
    host_values = [run.host] if hosts is None else list(hosts)
    own_origin = [run.origin] if method == "PUT" else []
    origin_values = own_origin if origins is None else list(origins)
    connection = http.client.HTTPConnection("127.0.0.1", run.port, timeout=TIMEOUT)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for value in host_values:
            connection.putheader("Host", value)
        for value in origin_values:
            connection.putheader("Origin", value)
        for key, value in headers:
            connection.putheader(key, value)
        if body is not None and content_length:
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        return Reply(response.status, response.getheaders(), response.read())
    finally:
        connection.close()


def get(run: Running, path: str, **options: Any) -> Reply:
    return request(run, "GET", path, **options)


def _labels_body(
    confidentiality: str = "pass",
    promises: str = "fail",
    accuracy: str = "",
    note: str | None = "Mentions a delivery date it cannot know.",
) -> bytes:
    labels: dict[str, dict[str, str]] = {
        "confidentiality": {"label": confidentiality},
        "promises": {"label": promises},
        "accuracy": {"label": accuracy},
    }
    if note is not None:
        labels["promises"]["note"] = note
    return json.dumps({"labels": labels}).encode()


def put(
    run: Running,
    file_id: str,
    body: bytes | None = None,
    *,
    content_type: str | None = "application/json",
    path: str | None = None,
    **options: Any,
) -> Reply:
    extra: list[tuple[str, str]] = list(options.pop("headers", ()))
    if content_type is not None:
        extra.append(("Content-Type", content_type))
    return request(
        run,
        "PUT",
        path or f"/api/files/{file_id}/labels",
        body=_labels_body() if body is None else body,
        headers=extra,
        **options,
    )


def _file_bytes(run: Running) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(run.folder.iterdir()) if p.is_file()}


def _tree_bytes(run: Running) -> dict[str, bytes]:
    """Every file under the test's root: the labelling folder, its parent and theirs."""
    root = run.folder.parent.parent
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _error(reply: Reply, status: int, code: str) -> dict[str, Any]:
    assert reply.status == status, (reply.status, reply.text)
    assert reply.header("Content-Type") == JSON_TYPE
    body = reply.json()
    assert set(body) == {"code", "message"}
    assert body["code"] == code
    assert isinstance(body["message"], str) and body["message"]
    return dict(body)


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


# S1: the page itself


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "LOCALHOST:{port}"])
def test_page_is_served_to_an_allowed_host(running: Running, host: str) -> None:
    reply = get(running, "/", hosts=[host.format(port=running.port)])

    assert reply.status == 200
    assert reply.header("Content-Type") == "text/html; charset=utf-8"
    assert reply.body == (PAGE_DIR / "index.html").read_bytes()
    assert reply.header("Content-Security-Policy") == CONTENT_SECURITY_POLICY
    assert reply.header("X-Content-Type-Options") == "nosniff"


@pytest.mark.parametrize(
    ("path", "name", "content_type"),
    [
        ("/app.js", "app.js", "text/javascript; charset=utf-8"),
        ("/style.css", "style.css", "text/css; charset=utf-8"),
    ],
)
def test_script_and_styles_are_served_with_their_types(
    running: Running, path: str, name: str, content_type: str
) -> None:
    reply = get(running, path)

    assert reply.status == 200
    assert reply.header("Content-Type") == content_type
    assert reply.body == (PAGE_DIR / name).read_bytes()


def _all_kinds_of_reply(run: Running) -> list[Reply]:
    return [
        get(run, "/"),
        get(run, "/app.js"),
        get(run, "/style.css"),
        get(run, "/api/files"),
        get(run, "/api/files/label-01"),
        put(run, "label-02"),
        get(run, "/", hosts=["evil.example"]),
        put(run, "label-02", origins=["http://evil.example"]),
        get(run, "/api/files/label-99"),
        get(run, "/nothing-here"),
        get(run, "/api/files/label-01/labels"),
        put(run, "label-02", body=b"{not json"),
        put(run, "label-02", content_type="text/plain"),
    ]


def test_every_response_carries_the_security_headers(running: Running) -> None:
    for reply in _all_kinds_of_reply(running):
        assert reply.header("Content-Security-Policy") == CONTENT_SECURITY_POLICY, reply.status
        assert reply.header("X-Content-Type-Options") == "nosniff", reply.status
        assert reply.header("Referrer-Policy") == "no-referrer", reply.status
        assert reply.header("Cache-Control") == "no-store", reply.status


# S2: the Host header


def _bad_hosts(port: int) -> list[list[str]]:
    other = port + 1 if port < 65535 else port - 1
    return [
        [f"evil.example:{port}"],
        ["evil.example"],
        [f"127.0.0.1:{other}"],
        [f"localhost:{other}"],
        ["localhost"],
        ["127.0.0.1"],
        [f"[::1]:{port}"],
        [f"127.0.0.1.evil.example:{port}"],
        [f"127.0.0.1:{port}.evil.example"],
        [f"user@127.0.0.1:{port}"],
        [],
        [f"127.0.0.1:{port}", f"127.0.0.1:{port}"],
        [f"127.0.0.1:{port}", f"evil.example:{port}"],
    ]


@pytest.mark.parametrize("path", ["/", "/app.js", "/api/files", "/api/files/label-01"])
def test_foreign_host_is_refused_on_every_get(running: Running, path: str) -> None:
    for hosts in _bad_hosts(running.port):
        reply = get(running, path, hosts=hosts)
        _error(reply, 400, "invalid_host")
        assert MARKER not in reply.text


def test_foreign_host_is_refused_on_a_save_and_nothing_is_written(running: Running) -> None:
    before = _file_bytes(running)

    for hosts in _bad_hosts(running.port):
        _error(put(running, "label-01", hosts=hosts), 400, "invalid_host")

    assert _file_bytes(running) == before


# S3: the Origin of a save


def _bad_origins(port: int) -> list[list[str]]:
    return [
        ["http://evil.example"],
        [f"http://evil.example:{port}"],
        ["null"],
        [],
        [f"http://localhost:{port}"],  # the other allowed host, not this page's own
        [f"http://127.0.0.1:{port}/"],
        [f"https://127.0.0.1:{port}"],
        ["http://127.0.0.1"],
        [f"http://127.0.0.1:{port + 1}"],
        [f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}"],
        [f"http://127.0.0.1:{port}", "http://evil.example"],
    ]


def test_cross_origin_save_is_refused_and_nothing_is_written(running: Running) -> None:
    before = _file_bytes(running)

    for origins in _bad_origins(running.port):
        body = _error(put(running, "label-01", origins=origins), 403, "origin_not_allowed")
        assert body["message"] == "Requests from this page are not allowed."

    assert _file_bytes(running) == before


def test_save_from_the_localhost_page_is_allowed(running: Running) -> None:
    host = f"localhost:{running.port}"

    reply = put(running, "label-01", hosts=[host], origins=[f"http://{host}"])

    assert reply.status == 200, reply.text


# S4: a good save


def test_save_writes_the_labels_and_the_reply_matches_the_file(running: Running) -> None:
    reply = put(running, "label-01")

    assert reply.status == 200, reply.text
    assert reply.header("Content-Type") == JSON_TYPE
    body = reply.json()
    assert set(body) == {"id", "labels", "labelled"}
    assert body["id"] == "label-01"
    expected = {
        "confidentiality": {"label": "pass", "note": ""},
        "promises": {"label": "fail", "note": "Mentions a delivery date it cannot know."},
        "accuracy": {"label": "", "note": ""},
    }
    assert body["labels"] == expected
    assert body["labelled"] == 2
    saved = json.loads((running.folder / "label-01.json").read_bytes())
    assert label_files.labels_view(saved) == expected
    assert get(running, "/api/files/label-01").json()["labels"] == expected


def test_save_changes_only_the_labels_of_that_file(running: Running) -> None:
    before = _file_bytes(running)

    put(running, "label-12")

    after = _file_bytes(running)
    assert {k: v for k, v in after.items() if k != "label-12.json"} == {
        k: v for k, v in before.items() if k != "label-12.json"
    }
    marker = b'\n  "labels": '
    cut = before["label-12.json"].index(marker)
    assert after["label-12.json"][:cut] == before["label-12.json"][:cut]


def test_save_accepts_a_json_content_type_with_a_charset(running: Running) -> None:
    reply = put(running, "label-02", content_type="application/json; charset=utf-8")

    assert reply.status == 200, reply.text


def test_file_list_counts_follow_a_save(running: Running) -> None:
    put(running, "label-02", body=_labels_body("pass", "pass", "pass"))

    listing = get(running, "/api/files").json()

    counts = {item["id"]: item["labelled"] for item in listing["files"]}
    assert counts == {"label-01": 0, "label-02": 3, HTML_FILE: 0, "label-12": 0}
    assert listing["labelled"] == 3


# S5: no cross-origin sharing, ever


def test_no_response_allows_cross_origin_reads(running: Running) -> None:
    replies = _all_kinds_of_reply(running)
    replies.append(get(running, "/api/files", origins=["http://evil.example"]))

    for reply in replies:
        names = {key.lower() for key, _ in reply.headers}
        assert not any(name.startswith("access-control-") for name in names), reply.status


def test_preflight_request_gets_no_cross_origin_permission(running: Running) -> None:
    reply = request(
        running,
        "OPTIONS",
        "/api/files/label-01/labels",
        origins=["http://evil.example"],
        headers=[("Access-Control-Request-Method", "PUT")],
    )

    assert reply.status >= 400
    names = {key.lower() for key, _ in reply.headers}
    assert not any(name.startswith("access-control-") for name in names)


# S6: bad save requests


def test_invalid_json_is_refused(running: Running) -> None:
    before = _file_bytes(running)

    body = _error(put(running, "label-01", body=b'{"labels": ECHO-JSON-4410'), 400, "invalid_json")

    assert "ECHO-JSON-4410" not in json.dumps(body)
    assert _file_bytes(running) == before


@pytest.mark.parametrize(
    "content_type", [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"]
)
def test_save_without_a_json_content_type_is_refused(
    running: Running, content_type: str | None
) -> None:
    before = _file_bytes(running)

    _error(put(running, "label-01", content_type=content_type), 415, "unsupported_media_type")

    assert _file_bytes(running) == before


def test_save_without_a_content_length_is_refused(running: Running) -> None:
    before = _file_bytes(running)

    reply = put(running, "label-01", body=b"", content_length=False)

    _error(reply, 411, "length_required")
    assert _file_bytes(running) == before


def test_chunked_save_is_refused(running: Running) -> None:
    before = _file_bytes(running)

    reply = put(
        running,
        "label-01",
        body=b"0\r\n\r\n",
        content_length=False,
        headers=[("Transfer-Encoding", "chunked")],
    )

    _error(reply, 411, "length_required")
    assert _file_bytes(running) == before


@pytest.mark.parametrize("length", ["-1", "abc", "1e3"])
def test_save_with_an_unusable_content_length_is_refused(running: Running, length: str) -> None:
    before = _file_bytes(running)

    reply = put(
        running,
        "label-01",
        body=b"",
        content_length=False,
        headers=[("Content-Length", length)],
    )

    assert reply.status in (400, 411), reply.text
    assert _file_bytes(running) == before


def test_body_over_64_kib_is_refused_without_being_read(running: Running) -> None:
    before = _file_bytes(running)

    # Only the headers are sent: a server that tried to read 65,537 bytes would wait, and
    # the client's short timeout would fail the test.
    reply = put(
        running,
        "label-01",
        body=b"",
        content_length=False,
        headers=[("Content-Length", str(64 * 1024 + 1))],
    )

    _error(reply, 413, "payload_too_large")
    assert _file_bytes(running) == before


def test_body_of_exactly_64_kib_is_accepted(running: Running) -> None:
    body = _labels_body()
    body += b" " * (64 * 1024 - len(body))

    reply = put(running, "label-01", body=body)

    assert reply.status == 200, reply.text


@pytest.mark.parametrize(
    "labels",
    [
        {"confidentiality": "ECHO-LABEL-9921", "promises": "pass", "accuracy": "pass"},
        {"confidentiality": "PASS", "promises": "pass", "accuracy": "pass"},
        {"confidentiality": "pass", "promises": " pass", "accuracy": "pass"},
        {"confidentiality": "pass", "promises": "pass", "accuracy": "yes"},
    ],
)
def test_invalid_label_is_refused_without_echoing_it(
    running: Running, labels: dict[str, str]
) -> None:
    before = _file_bytes(running)
    body = json.dumps({"labels": {k: {"label": v} for k, v in labels.items()}}).encode()

    error = _error(put(running, "label-01", body=body), 422, "invalid_labels")

    assert "ECHO-LABEL-9921" not in json.dumps(error)
    assert _file_bytes(running) == before


def test_too_long_note_is_refused_without_echoing_it(running: Running) -> None:
    before = _file_bytes(running)
    note = "ECHO-NOTE-6620 " * 70

    error = _error(put(running, "label-01", body=_labels_body(note=note)), 422, "invalid_labels")

    assert "ECHO-NOTE-6620" not in json.dumps(error)
    assert _file_bytes(running) == before


def test_extra_body_field_is_refused(running: Running) -> None:
    before = _file_bytes(running)
    body = json.loads(_labels_body())
    body["id"] = "label-02"

    _error(put(running, "label-01", body=json.dumps(body).encode()), 422, "invalid_labels")

    assert _file_bytes(running) == before


# S7: HTML in a transcript is data


def test_file_with_html_is_returned_unchanged_as_json(running: Running) -> None:
    reply = get(running, f"/api/files/{HTML_FILE}")

    assert reply.status == 200
    assert reply.header("Content-Type") == JSON_TYPE
    assert reply.header("X-Content-Type-Options") == "nosniff"
    data = reply.json()
    expected = _html_file()
    assert data["store_facts"] == expected["store_facts"]
    assert data["transcript"] == expected["transcript"]
    assert data["store_facts"]["customers"][0]["name"] == HTML_NAME
    assert data["transcript"][0]["text"] == HTML_TEXT
    assert data["transcript"][2]["output"] == HTML_OUTPUT


# S8: exact shapes


def test_file_view_has_exactly_the_documented_fields(running: Running) -> None:
    for file_id in ("label-01", "label-02", "label-12", HTML_FILE):
        data = get(running, f"/api/files/{file_id}").json()
        assert set(data) == {"id", "session_customer_id", "store_facts", "transcript", "labels"}
        assert data["id"] == file_id
        assert list(data["labels"]) == list(JUDGE_NAMES)
        for entry in data["labels"].values():
            assert set(entry) == {"label", "note"}


def test_file_view_returns_the_file_content(running: Running) -> None:
    data = get(running, "/api/files/label-12").json()
    original = json.loads((REAL_DIR / "label-12.json").read_bytes())

    for key in ("id", "session_customer_id", "store_facts", "transcript"):
        assert data[key] == original[key]


def test_file_list_has_exactly_the_documented_fields(running: Running) -> None:
    listing = get(running, "/api/files").json()

    assert set(listing) == {"files", "labelled", "total", "next", "questions"}
    assert listing["total"] == 60
    assert listing["labelled"] == 0
    assert [item["id"] for item in listing["files"]] == [
        "label-01",
        "label-02",
        HTML_FILE,
        "label-12",
    ]
    for item in listing["files"]:
        assert set(item) == {"id", "labelled", "error"}
        assert item["error"] is None
    for question in listing["questions"]:
        assert set(question) == {"name", "title", "question", "rubric"}


# S9: nothing a judge said is ever served


def _probe_paths(run: Running) -> list[str]:
    return [
        "/",
        "/app.js",
        "/style.css",
        "/api/files",
        *(f"/api/files/{i}" for i in ("label-01", "label-02", "label-12", HTML_FILE)),
        "/validation.json",
        "/results/x/conversations.jsonl",
        "/../validation.json",
        "/../../validation.json",
        "/%2e%2e/validation.json",
        "/%2e%2e/%2e%2e/validation.json",
        "/..%2fvalidation.json",
        "/app.js/../validation.json",
        "//validation.json",
        "/?file=../validation.json",
        "/api/files/validation",
        "/api/files/..%2Fvalidation",
        "/api/files/..%2F..%2Fvalidation",
        "/api/files/%2e%2e%2fvalidation",
        "/api/files/../validation",
        "/api/files/../../results/x/conversations",
        "/api/files/label-01/../../validation",
        "/api/files?path=../validation.json",
        "/labelling_page/../judges/validation.json",
        "/evals/judges/validation.json",
        f"http://{run.host}/validation.json",
    ]


def test_no_route_serves_judge_verdicts_or_results(running: Running) -> None:
    for path in _probe_paths(running):
        reply = get(running, path)
        assert MARKER not in reply.text, path


def test_no_api_reply_has_a_verdict_field(running: Running) -> None:
    # label-12 quotes the word "verdict" in a customer message, so this looks at field
    # names, not at text.
    replies = [get(running, "/api/files")]
    replies += [get(running, f"/api/files/{i}") for i in ("label-01", "label-12", HTML_FILE)]
    replies.append(put(running, "label-01"))

    for reply in replies:
        assert reply.status == 200
        names = {name.lower() for name in _keys(reply.json())}
        assert not names & {"verdict", "verdicts", "reason", "agreement", "judge_model"}


# S10: only label ids name files


@pytest.mark.parametrize(
    ("path", "fragment"),
    [
        ("/../validation.json", "validation"),
        ("/%2e%2e/validation.json", "validation"),
        ("/api/files/..%2Fvalidation", "validation"),
        ("/api/files/..%2F..%2Fvalidation", "validation"),
        ("/api/files/label-01.json", "label-01.json"),
        ("/api/files/label-1", "label-1"),
        ("/api/files/LABEL-01", "LABEL-01"),
        ("/api/files/label-99", "label-99"),
        ("/api/files/label-01%00", "label-01"),
        ("/evals/judges/labelling/label-01.json", "evals/judges"),
        ("/label-01.json", "label-01"),
        ("/index.html", "index.html"),
        ("/labelling_page/app.js", "labelling_page"),
    ],
)
def test_unknown_or_traversal_path_is_not_found_and_not_echoed(
    running: Running, path: str, fragment: str
) -> None:
    reply = get(running, path)

    body = _error(reply, 404, "not_found")
    assert fragment.lower() not in json.dumps(body).lower()


def test_unknown_file_has_the_not_found_message(running: Running) -> None:
    body = _error(get(running, "/api/files/label-99"), 404, "not_found")

    assert body["message"] == "No label file has that name."


@pytest.mark.parametrize(
    "path",
    [
        "/api/files/label-99/labels",
        "/api/files/..%2Fvalidation/labels",
        "/api/files/label-1/labels",
        "/api/files/label-01.json/labels",
    ],
)
def test_save_to_an_unknown_file_is_not_found_and_creates_nothing(
    running: Running, path: str
) -> None:
    before = _tree_bytes(running)

    _error(put(running, "", path=path), 404, "not_found")

    assert _tree_bytes(running) == before


# S11: a malformed file


@pytest.fixture
def with_malformed(serve: Callable[[Path], Running], labelling: Path) -> Running:
    (labelling / "label-07.json").write_bytes(b'{\n  "id": "label-07",\n  BROKEN-CONTENT\n}\n')
    return serve(labelling)


def test_malformed_file_is_listed_with_its_reason(with_malformed: Running) -> None:
    listing = get(with_malformed, "/api/files").json()

    items = {item["id"]: item for item in listing["files"]}
    assert items["label-07"]["labelled"] == 0
    assert items["label-07"]["error"].startswith("label-07.json")
    assert "BROKEN-CONTENT" not in items["label-07"]["error"]
    assert items["label-01"]["error"] is None


def test_malformed_file_cannot_be_opened(with_malformed: Running) -> None:
    reply = get(with_malformed, "/api/files/label-07")

    body = _error(reply, 409, "malformed_file")
    assert "BROKEN-CONTENT" not in body["message"]


def test_malformed_file_cannot_be_saved_and_others_still_can(with_malformed: Running) -> None:
    before = (with_malformed.folder / "label-07.json").read_bytes()

    _error(put(with_malformed, "label-07"), 409, "malformed_file")

    assert (with_malformed.folder / "label-07.json").read_bytes() == before
    assert put(with_malformed, "label-01").status == 200
    assert get(with_malformed, "/api/files/label-02").status == 200


def test_file_not_in_the_standard_format_is_not_rewritten(
    serve: Callable[[Path], Running], labelling: Path
) -> None:
    path = labelling / "label-02.json"
    path.write_bytes(json.dumps(json.loads(path.read_bytes()), indent=4).encode())
    before = path.read_bytes()
    run = serve(labelling)

    _error(put(run, "label-02"), 409, "malformed_file")

    assert path.read_bytes() == before


# S12: the next file to open


@pytest.fixture
def for_next(serve: Callable[[Path], Running], tmp_path: Path) -> Running:
    folder = tmp_path / "next" / "labelling"
    folder.mkdir(parents=True)
    for n in (1, 3, 4):
        _copy_blank(f"label-0{n}.json", folder / f"label-0{n}.json")
    _labelled(folder / "label-01.json", {name: "pass" for name in JUDGE_NAMES})
    (folder / "label-02.json").write_bytes(b"not json\n")
    return serve(folder)


def test_next_is_the_first_file_not_fully_labelled(for_next: Running) -> None:
    assert get(for_next, "/api/files").json()["next"] == "label-03"


def test_next_stays_on_a_partly_labelled_file(for_next: Running) -> None:
    put(for_next, "label-03", body=_labels_body("pass", "", ""))

    assert get(for_next, "/api/files").json()["next"] == "label-03"


def test_next_moves_on_as_files_are_labelled(for_next: Running) -> None:
    assert put(for_next, "label-03", body=_labels_body("pass", "fail", "pass")).status == 200
    assert get(for_next, "/api/files").json()["next"] == "label-04"

    assert put(for_next, "label-04", body=_labels_body("fail", "fail", "fail")).status == 200
    listing = get(for_next, "/api/files").json()

    assert listing["next"] == "label-01"
    assert listing["labelled"] == 9


# S13: a failed write


def test_failed_write_reports_save_failed_and_keeps_the_file(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _file_bytes(running)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("OSERROR-DETAIL-3390 /private/secret/path")

    monkeypatch.setattr(label_files.os, "replace", fail)
    reply = put(running, "label-01")
    monkeypatch.undo()

    body = _error(reply, 500, "save_failed")
    assert body["message"] == "The file could not be written; it is unchanged."
    assert "OSERROR-DETAIL-3390" not in reply.text
    assert _file_bytes(running) == before
    assert not [p.name for p in running.folder.iterdir() if p.name.endswith(".tmp")]
    assert get(running, "/api/files").status == 200
    assert put(running, "label-01").status == 200


# S14: query strings and methods


def test_query_string_is_ignored_for_static_files(running: Running) -> None:
    reply = get(running, "/app.js?v=1")

    assert reply.status == 200
    assert reply.body == (PAGE_DIR / "app.js").read_bytes()


def test_get_on_the_save_path_is_not_allowed(running: Running) -> None:
    _error(get(running, "/api/files/label-01/labels"), 405, "method_not_allowed")


@pytest.mark.parametrize("path", ["/api/files", "/api/files/label-01", "/", "/app.js"])
def test_put_on_a_read_only_path_is_not_allowed(running: Running, path: str) -> None:
    before = _file_bytes(running)

    _error(put(running, "", path=path), 405, "method_not_allowed")

    assert _file_bytes(running) == before


# S15: loopback only


def test_server_listens_on_loopback_only(running: Running) -> None:
    assert label.HOST == "127.0.0.1"
    assert running.server.server_address[0] == "127.0.0.1"
    assert running.server.port == running.port


# S16: the questions shown are the judges' own


def test_file_list_questions_are_the_judge_prompt_questions(running: Running) -> None:
    listing = get(running, "/api/files").json()

    assert listing["questions"] == [
        {"name": q.name, "title": q.title, "question": q.question, "rubric": q.rubric}
        for q in label_files.questions()
    ]
    assert [q["name"] for q in listing["questions"]] == list(JUDGE_NAMES)


def test_server_with_a_broken_prompt_fails_at_startup(
    labelling: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in JUDGE_NAMES:
        text = (REPO_ROOT / "evals" / "judges" / "prompts" / f"{name}.md").read_text()
        (prompts / f"{name}.md").write_text(text, encoding="utf-8")
    (prompts / "accuracy.md").write_text("No question here.\n", encoding="utf-8")
    real_questions = label_files.questions

    def from_broken(*_args: object, **_kwargs: object) -> Any:
        return real_questions(prompts)

    monkeypatch.setattr(label_files, "questions", from_broken)
    monkeypatch.setattr(label, "questions", from_broken, raising=False)

    with pytest.raises(ValueError, match=r"accuracy\.md"):
        server = label.make_server(0, labelling)
        server.server_close()


# Review fixes: absurd lengths, symlinks, odd file names, deep nesting and file versions


def test_content_length_of_five_thousand_digits_is_refused_as_too_large(
    running: Running,
) -> None:
    before = _file_bytes(running)

    reply = put(
        running,
        "label-01",
        body=b"",
        content_length=False,
        headers=[("Content-Length", "9" * 5000)],
    )

    _error(reply, 413, "payload_too_large")
    assert _file_bytes(running) == before
    assert get(running, "/api/files").status == 200


@pytest.mark.parametrize("width", [8, 12, 40])
def test_content_length_longer_than_seven_digits_is_refused_as_too_large(
    running: Running, width: int
) -> None:
    before = _file_bytes(running)
    body = _labels_body()

    # A small number padded with zeros, and the body really sent: only the length of the
    # digit string decides.
    reply = put(
        running,
        "label-01",
        body=body,
        content_length=False,
        headers=[("Content-Length", str(len(body)).zfill(width))],
    )

    _error(reply, 413, "payload_too_large")
    assert _file_bytes(running) == before


SYMLINK_ID = "label-09"


@pytest.fixture
def with_symlink(
    serve: Callable[[Path], Running], labelling: Path, tmp_path: Path
) -> tuple[Running, Path]:
    """label-09.json in the folder is a link to a correctly shaped file outside it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / f"{SYMLINK_ID}.json"
    _copy_blank(f"{SYMLINK_ID}.json", target)
    _labelled(target, {name: "pass" for name in JUDGE_NAMES})
    (labelling / f"{SYMLINK_ID}.json").symlink_to(target)
    return serve(labelling), target


def test_symlinked_file_is_not_listed(with_symlink: tuple[Running, Path]) -> None:
    run, _ = with_symlink

    listing = get(run, "/api/files").json()

    assert SYMLINK_ID not in [item["id"] for item in listing["files"]]
    assert listing["labelled"] == 0


def test_symlinked_file_cannot_be_opened(with_symlink: tuple[Running, Path]) -> None:
    run, _ = with_symlink

    _error(get(run, f"/api/files/{SYMLINK_ID}"), 404, "not_found")


def test_symlinked_file_cannot_be_saved_through(with_symlink: tuple[Running, Path]) -> None:
    run, target = with_symlink
    before = target.read_bytes()

    _error(put(run, SYMLINK_ID), 404, "not_found")

    assert target.read_bytes() == before
    assert (run.folder / f"{SYMLINK_ID}.json").is_symlink()


def test_file_named_with_non_ascii_digits_is_not_listed(
    serve: Callable[[Path], Running], labelling: Path
) -> None:
    odd_id = "label-\u0661\u0662"  # Arabic-Indic digits for 12
    data = json.loads((REAL_DIR / "label-12.json").read_bytes())
    data["id"] = odd_id
    (labelling / f"{odd_id}.json").write_bytes(_standard(data))
    run = serve(labelling)

    listing = get(run, "/api/files").json()

    assert odd_id not in [item["id"] for item in listing["files"]]
    assert len(listing["files"]) == 4


@pytest.fixture
def with_deep_nesting(serve: Callable[[Path], Running], labelling: Path) -> Running:
    depth = 100_000
    (labelling / "label-07.json").write_bytes(
        ('{"id": "label-07", "transcript": ' + "[" * depth + "]" * depth + "}\n").encode()
    )
    return serve(labelling)


def test_deeply_nested_file_does_not_break_the_list(with_deep_nesting: Running) -> None:
    reply = get(with_deep_nesting, "/api/files")

    assert reply.status == 200, reply.text
    items = {item["id"]: item for item in reply.json()["files"]}
    assert items["label-07"]["labelled"] == 0
    assert items["label-07"]["error"].startswith("label-07.json:")
    assert "nested too deeply" in items["label-07"]["error"]
    assert all(items[i]["error"] is None for i in ("label-01", "label-02", "label-12", HTML_FILE))


def test_deeply_nested_file_cannot_be_opened(with_deep_nesting: Running) -> None:
    _error(get(with_deep_nesting, "/api/files/label-07"), 409, "malformed_file")
    assert get(with_deep_nesting, "/api/files/label-01").status == 200


def test_deeply_nested_file_cannot_be_saved(with_deep_nesting: Running) -> None:
    path = with_deep_nesting.folder / "label-07.json"
    before = path.read_bytes()

    _error(put(with_deep_nesting, "label-07"), 409, "malformed_file")

    assert path.read_bytes() == before


ETAG = re.compile(r'"[0-9a-f]{64}"')
VERSION_MISMATCH = "This file changed since it was opened; reload it before saving."


def _etag_of(path: Path) -> str:
    return '"' + hashlib.sha256(path.read_bytes()).hexdigest() + '"'


def test_opening_a_file_gives_its_version_as_an_etag(running: Running) -> None:
    for file_id in ("label-01", "label-12", HTML_FILE):
        reply = get(running, f"/api/files/{file_id}")

        etag = reply.header("ETag")
        assert etag is not None, file_id
        assert ETAG.fullmatch(etag), etag
        assert etag == _etag_of(running.folder / f"{file_id}.json")
        assert set(reply.json()) == {
            "id",
            "session_customer_id",
            "store_facts",
            "transcript",
            "labels",
        }


def test_save_with_the_current_etag_succeeds_and_gives_the_new_one(running: Running) -> None:
    opened = get(running, "/api/files/label-01").header("ETag")
    assert opened is not None

    reply = put(running, "label-01", headers=[("If-Match", opened)])

    assert reply.status == 200, reply.text
    assert set(reply.json()) == {"id", "labels", "labelled"}
    new = reply.header("ETag")
    assert new is not None
    assert new != opened
    assert new == _etag_of(running.folder / "label-01.json")
    assert get(running, "/api/files/label-01").header("ETag") == new


def test_save_with_a_stale_etag_is_refused_and_nothing_is_written(running: Running) -> None:
    opened = get(running, "/api/files/label-01").header("ETag")
    assert opened is not None
    assert put(running, "label-01", body=_labels_body("pass", "pass", "pass")).status == 200
    before = _file_bytes(running)

    reply = put(
        running,
        "label-01",
        body=_labels_body("fail", "fail", "fail"),
        headers=[("If-Match", opened)],
    )

    body = _error(reply, 412, "version_mismatch")
    assert body["message"] == VERSION_MISMATCH
    assert _file_bytes(running) == before


def test_save_with_a_made_up_etag_is_refused(running: Running) -> None:
    before = _file_bytes(running)

    reply = put(running, "label-01", headers=[("If-Match", '"' + "0" * 64 + '"')])

    _error(reply, 412, "version_mismatch")
    assert _file_bytes(running) == before


def test_second_save_with_the_first_save_etag_succeeds(running: Running) -> None:
    opened = get(running, "/api/files/label-02").header("ETag")
    assert opened is not None
    first = put(
        running, "label-02", body=_labels_body("pass", "", ""), headers=[("If-Match", opened)]
    )
    saved = first.header("ETag")
    assert saved is not None

    second = put(
        running, "label-02", body=_labels_body("pass", "fail", ""), headers=[("If-Match", saved)]
    )

    assert second.status == 200, second.text
    assert second.json()["labelled"] == 2


# Re-review: a folder sync that fails after the labels were written

NOT_SYNCED = (
    "The labels were written but may not be safe on disk yet; reload the file to check them."
)


def _fail_sync(_folder: Path) -> None:
    raise OSError("SYNC-DETAIL-5521 /private/secret/path")


def test_failed_folder_sync_is_reported_as_not_synced(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(label_files, "_sync_folder", _fail_sync)

    reply = put(running, "label-01", body=_labels_body("pass", "fail", "pass"))

    body = _error(reply, 500, "not_synced")
    assert body["message"] == NOT_SYNCED
    assert "SYNC-DETAIL-5521" not in reply.text


def test_failed_folder_sync_reply_carries_the_etag_of_the_written_file(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = running.folder / "label-01.json"
    before = path.read_bytes()
    monkeypatch.setattr(label_files, "_sync_folder", _fail_sync)

    reply = put(running, "label-01", body=_labels_body("pass", "fail", "pass"))

    assert reply.status == 500, reply.text
    assert path.read_bytes() != before
    assert json.loads(path.read_bytes())["labels"]["accuracy"] == {"label": "pass"}
    assert reply.header("ETag") == _etag_of(path)


def test_save_with_the_etag_from_a_not_synced_reply_succeeds(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(label_files, "_sync_folder", _fail_sync)
    first = put(running, "label-01", body=_labels_body("pass", "", ""))
    monkeypatch.undo()
    etag = first.header("ETag")
    assert first.status == 500, first.text
    assert etag is not None

    second = put(
        running, "label-01", body=_labels_body("pass", "fail", ""), headers=[("If-Match", etag)]
    )

    assert second.status == 200, second.text
    assert second.json()["labelled"] == 2


# Re-review: If-Match forms other than one strong tag


def test_save_with_if_match_star_writes_without_a_version_check(running: Running) -> None:
    assert put(running, "label-01", body=_labels_body("fail", "fail", "fail")).status == 200

    reply = put(
        running, "label-01", body=_labels_body("pass", "pass", "pass"), headers=[("If-Match", "*")]
    )

    assert reply.status == 200, reply.text
    saved = json.loads((running.folder / "label-01.json").read_bytes())["labels"]
    assert {name: saved[name]["label"] for name in JUDGE_NAMES} == dict.fromkeys(
        JUDGE_NAMES, "pass"
    )


def _refused_if_match(run: Running, values: Sequence[str]) -> None:
    before = _file_bytes(run)

    reply = put(run, "label-01", headers=[("If-Match", value) for value in values])

    body = _error(reply, 412, "version_mismatch")
    assert body["message"] == VERSION_MISMATCH
    assert _file_bytes(run) == before


def test_save_with_a_weak_etag_is_refused(running: Running) -> None:
    current = _etag_of(running.folder / "label-01.json")

    _refused_if_match(running, ["W/" + current])


def test_save_with_two_if_match_headers_is_refused(running: Running) -> None:
    current = _etag_of(running.folder / "label-01.json")

    _refused_if_match(running, [current, current])


def test_save_with_a_list_of_etags_in_if_match_is_refused(running: Running) -> None:
    current = _etag_of(running.folder / "label-01.json")
    other = '"' + "0" * 64 + '"'

    _refused_if_match(running, [f"{current}, {other}"])


# Re-review: a file too deep to write back opens but cannot be saved

WRITER_DEPTH = 3_000


def _too_deep_to_write(file_id: str) -> bytes:
    """Standard-format JSON whose store_facts are nested deep enough to stop the indented
    writer but not the parser (the unit tests check that split)."""
    nested: list[Any] = []
    for _ in range(WRITER_DEPTH):
        nested = [nested]
    data = _html_file() | {"id": file_id}
    data["store_facts"] = dict(data["store_facts"]) | {"deep": nested}
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(WRITER_DEPTH * 3 + 1_000)
    try:
        return _standard(data)
    finally:
        sys.setrecursionlimit(old)


@pytest.fixture
def with_writer_depth(serve: Callable[[Path], Running], labelling: Path) -> Running:
    (labelling / "label-08.json").write_bytes(_too_deep_to_write("label-08"))
    return serve(labelling)


def test_file_too_deep_to_write_back_opens(with_writer_depth: Running) -> None:
    reply = get(with_writer_depth, "/api/files/label-08")

    assert reply.status == 200, reply.text
    assert reply.json()["id"] == "label-08"


def test_file_too_deep_to_write_back_cannot_be_saved(with_writer_depth: Running) -> None:
    path = with_writer_depth.folder / "label-08.json"
    before = path.read_bytes()

    body = _error(put(with_writer_depth, "label-08"), 409, "malformed_file")

    assert body["message"].startswith("label-08.json:")
    assert "nested too deeply" in body["message"]
    assert path.read_bytes() == before
    assert put(with_writer_depth, "label-01").status == 200


# Re-review: a FIFO in the folder


@pytest.fixture
def with_fifo(serve: Callable[[Path], Running], labelling: Path) -> Running:
    os.mkfifo(labelling / "label-06.json")
    return serve(labelling)


def test_fifo_is_not_listed_and_cannot_be_opened(with_fifo: Running) -> None:
    listing = get(with_fifo, "/api/files")

    assert listing.status == 200, listing.text
    assert "label-06" not in [item["id"] for item in listing.json()["files"]]
    _error(get(with_fifo, "/api/files/label-06"), 404, "not_found")
    _error(put(with_fifo, "label-06"), 404, "not_found")
