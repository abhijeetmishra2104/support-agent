"""The judge labelling page: `python -m evals.label [--port N] [--check]`.

A small local server for the owner to hand-label the 20 transcripts in
`evals/judges/labelling/`. It serves three static files from `evals/labelling_page/` and
a JSON API over the label files, and nothing else: there is no route to any judge output,
so the page cannot show what a judge said and anchor the owner's labels on it.

The server listens on 127.0.0.1 only. Because a page on any other site could still send
requests to it, it also refuses a Host header that is not its own address (DNS
rebinding) and a save whose Origin is not its own page (cross-site requests), and it
never sends a CORS header.

`--check` starts no server: it prints how many of the 60 questions are labelled and exits
0 only when every one is, which is when `python -m evals.validate_judges` can run.
"""

import argparse
import errno
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from evals.judges.judge import JUDGE_NAMES
from evals.label_files import (
    DEFAULT_LABELLING_DIR,
    EXPECTED_FILES,
    LABELLED_VALUES,
    TOTAL_QUESTIONS,
    FileStatus,
    FolderSyncError,
    InvalidLabels,
    LabelFileError,
    UnknownFile,
    VersionMismatch,
    count_labelled,
    file_path,
    file_version,
    first_unlabelled,
    labels_view,
    load_with_version,
    parse_labels,
    questions,
    save_labels,
    serialise,
    statuses,
)

# Looked up when main() runs, so tests can point it at a copy of the folder.
LABELLING_DIR: Path = DEFAULT_LABELLING_DIR
STATIC_DIR: Final = Path(__file__).resolve().parent / "labelling_page"
HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 8765
MAX_BODY_BYTES: Final = 64 * 1024
# Seven digits reach 9,999,999 bytes, far above the limit; a longer string is refused
# as too large, even when zero-padded, without converting it.
MAX_LENGTH_DIGITS: Final = 7
JSON_TYPE: Final = "application/json; charset=utf-8"

# The only files served: a fixed table, so no request path ever reaches the file system.
STATIC_FILES: Final[Mapping[str, tuple[str, str]]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
CONTENT_SECURITY_POLICY: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
SECURITY_HEADERS: Final = (
    ("Content-Security-Policy", CONTENT_SECURITY_POLICY),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
)

FILE_ROUTE: Final = re.compile(r"/api/files/([^/]+)")
SAVE_ROUTE: Final = re.compile(r"/api/files/([^/]+)/labels")
DIGITS: Final = re.compile(r"[0-9]+")
STRONG_ETAG: Final = re.compile(r'"([0-9a-f]{64})"')

NOT_FOUND: Final = "No label file has that name."
SAVE_FAILED: Final = "The file could not be written; it is unchanged."
VERSION_MISMATCH: Final = "This file changed since it was opened; reload it before saving."
NOT_SYNCED: Final = (
    "The labels were written but may not be safe on disk yet; reload the file to check them."
)


class LabelServer(ThreadingHTTPServer):
    """Serves one labelling folder on 127.0.0.1.

    Threaded because a browser keeps idle speculative connections open, which would stall
    a server that handles one connection at a time; saves are serialised by the lock in
    evals.label_files.
    """

    daemon_threads = True
    allow_reuse_port = False

    def __init__(self, port: int, folder: Path) -> None:
        # Read before binding, so a broken prompt stops start-up with nothing listening.
        self.questions = questions()
        self.folder = folder
        super().__init__((HOST, port), LabelHandler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def allowed_hosts(self) -> frozenset[str]:
        return frozenset({f"127.0.0.1:{self.port}", f"localhost:{self.port}"})


class LabelHandler(BaseHTTPRequestHandler):
    server: LabelServer
    # Drops a connection that sends nothing, so an idle socket cannot hold a thread.
    timeout = 30
    server_version = "labelling"
    sys_version = ""

    def do_GET(self) -> None:
        if not self._host_allowed():
            return
        path = urlsplit(self.path).path
        if path in STATIC_FILES:
            self._send_static(path)
        elif path == "/api/files":
            self._send_json(HTTPStatus.OK, self._listing())
        elif match := FILE_ROUTE.fullmatch(path):
            self._send_file(match.group(1))
        elif SAVE_ROUTE.fullmatch(path):
            self._method_not_allowed()
        else:
            self._not_found()

    def do_PUT(self) -> None:
        if not self._host_allowed() or not self._origin_allowed():
            return
        path = urlsplit(self.path).path
        match = SAVE_ROUTE.fullmatch(path)
        if match is None:
            if path in STATIC_FILES or path == "/api/files" or FILE_ROUTE.fullmatch(path):
                self._method_not_allowed()
            else:
                self._not_found()
            return
        body = self._read_json_body()
        if body is not None:
            self._save(match.group(1), body[0])

    def end_headers(self) -> None:
        # Here rather than in each reply, so the stdlib's own error pages carry them too.
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        """Silent: request lines would only repeat what the page shows."""

    # Who may ask

    def _host_allowed(self) -> bool:
        """Exactly one Host header naming this server's own address. A DNS-rebinding page
        reaches 127.0.0.1 under its own host name, which this refuses."""
        values = self.headers.get_all("Host") or []
        if len(values) == 1 and values[0].strip().lower() in self.server.allowed_hosts():
            return True
        self._send_error(
            HTTPStatus.BAD_REQUEST,
            "invalid_host",
            "Open this page at 127.0.0.1 or localhost on the port it was started on.",
        )
        return False

    def _origin_allowed(self) -> bool:
        """A save must come from this page: exactly one Origin, equal to the address the
        request was sent to. A missing Origin is refused too, since browsers always send
        one on a PUT."""
        values = self.headers.get_all("Origin") or []
        own = "http://" + str(self.headers["Host"]).strip().lower()
        if len(values) == 1 and values[0].strip() == own:
            return True
        self._send_error(
            HTTPStatus.FORBIDDEN, "origin_not_allowed", "Requests from this page are not allowed."
        )
        return False

    # Reading a save request

    def _read_json_body(self) -> tuple[object] | None:
        """The parsed body in a 1-tuple (the body itself may be null), or None after an
        error reply. Nothing is read until the length and type are known to be fine."""
        length = self._body_length()
        if length is None or not self._is_json_type():
            return None
        raw = self.rfile.read(length)
        try:
            if len(raw) != length:
                raise ValueError("short body")
            return (json.loads(raw.decode("utf-8")),)
        except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
            self._send_error(HTTPStatus.BAD_REQUEST, "invalid_json", "The body is not JSON.")
            return None

    def _body_length(self) -> int | None:
        lengths = self.headers.get_all("Content-Length") or []
        usable = len(lengths) == 1 and DIGITS.fullmatch(lengths[0].strip()) is not None
        if self.headers.get_all("Transfer-Encoding") or not usable:
            self._send_error(
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
                "Send the body with a Content-Length in bytes.",
            )
            return None
        digits = lengths[0].strip()
        # Judged by its digit count first: int() of thousands of digits is slow, and past
        # Python's 4,300-digit limit it raises, which would crash this handler.
        if len(digits) > MAX_LENGTH_DIGITS or int(digits) > MAX_BODY_BYTES:
            self._send_error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"The body is larger than {MAX_BODY_BYTES} bytes.",
            )
            return None
        return int(digits)

    def _is_json_type(self) -> bool:
        """application/json only: a cross-site form can send text/plain or form data
        without a preflight, but never this type."""
        values = self.headers.get_all("Content-Type") or []
        if len(values) == 1 and values[0].split(";", 1)[0].strip().lower() == "application/json":
            return True
        self._send_error(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "Send the labels as application/json.",
        )
        return False

    # The routes

    def _send_static(self, path: str) -> None:
        name, content_type = STATIC_FILES[path]
        self._send(HTTPStatus.OK, (STATIC_DIR / name).read_bytes(), content_type)

    def _listing(self) -> dict[str, Any]:
        items = statuses(self.server.folder)
        return {
            "files": [asdict(item) for item in items],
            "labelled": sum(item.labelled for item in items),
            "total": TOTAL_QUESTIONS,
            "next": _next_file(items),
            "questions": [asdict(question) for question in self.server.questions],
        }

    def _send_file(self, file_id: str) -> None:
        try:
            data, version = load_with_version(file_path(self.server.folder, file_id))
        except UnknownFile:
            self._not_found()
            return
        except LabelFileError as error:
            self._send_error(HTTPStatus.CONFLICT, "malformed_file", str(error))
            return
        fields = ("id", "session_customer_id", "store_facts", "transcript")
        view = {key: data[key] for key in fields} | {"labels": labels_view(data)}
        self._send_json(HTTPStatus.OK, view, etag=version)

    def _save(self, file_id: str, body: object) -> None:
        try:
            labels = parse_labels(body)
        except InvalidLabels as error:
            self._send_error(HTTPStatus.UNPROCESSABLE_ENTITY, "invalid_labels", str(error))
            return
        try:
            data = save_labels(self.server.folder, file_id, labels, self._expected_version())
        except UnknownFile:
            self._not_found()
            return
        except VersionMismatch:
            self._send_error(HTTPStatus.PRECONDITION_FAILED, "version_mismatch", VERSION_MISMATCH)
            return
        except LabelFileError as error:
            self._send_error(HTTPStatus.CONFLICT, "malformed_file", str(error))
            return
        except FolderSyncError as error:
            # The file did change, so this is not "save_failed": the page must not save its
            # copy again on the old version. The ETag is the version now on disk.
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"code": "not_synced", "message": NOT_SYNCED},
                etag=error.version,
            )
            return
        except OSError:
            # The OS message can hold local paths; the file is unchanged either way.
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "save_failed", SAVE_FAILED)
            return
        labelled = sum(data["labels"][name]["label"] in LABELLED_VALUES for name in JUDGE_NAMES)
        reply = {"id": file_id, "labels": labels_view(data), "labelled": labelled}
        # save_labels wrote exactly serialise(data), so this is the new file's version.
        self._send_json(HTTPStatus.OK, reply, etag=file_version(serialise(data)))

    def _expected_version(self) -> str | None:
        """The version named by If-Match, which is optional: None when absent or "*".
        Anything but one strong ETag of this server's form can match no file, so it gives
        a value that never equals a version and the save is refused rather than forced."""
        values = self.headers.get_all("If-Match") or []
        if not values or (len(values) == 1 and values[0].strip() == "*"):
            return None
        match = STRONG_ETAG.fullmatch(values[0].strip()) if len(values) == 1 else None
        return match.group(1) if match else ""

    # Replies

    def _not_found(self) -> None:
        # One fixed message: the requested path is never echoed back.
        self._send_error(HTTPStatus.NOT_FOUND, "not_found", NOT_FOUND)

    def _method_not_allowed(self) -> None:
        self._send_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed", "That method is not allowed here."
        )

    def _send_error(self, status: HTTPStatus, code: str, message: str) -> None:
        self._send_json(status, {"code": code, "message": message})

    def _send_json(
        self, status: HTTPStatus, body: Mapping[str, Any], etag: str | None = None
    ) -> None:
        # ASCII escapes: a lone surrogate in a file still gives a reply the browser parses.
        self._send(status, json.dumps(body).encode("ascii"), JSON_TYPE, etag)

    def _send(
        self, status: HTTPStatus, payload: bytes, content_type: str, etag: str | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if etag is not None:
            self.send_header("ETag", f'"{etag}"')
        self.end_headers()
        self.wfile.write(payload)


def _next_file(items: list[FileStatus]) -> str | None:
    """The file the page opens first: the first not fully labelled, or once all are, the
    first readable one so the owner can still review."""
    readable = [item.id for item in items if item.error is None]
    return first_unlabelled(items) or (readable[0] if readable else None)


def make_server(port: int, folder: Path) -> LabelServer:
    return LabelServer(port, folder)


# The command line


def check(folder: Path) -> int:
    """Print what is labelled; 0 when all 60 questions in all 20 files are."""
    result = count_labelled(folder)
    for error in result.errors:
        print(error)
    for name in JUDGE_NAMES:
        print(f"{name}: {result.per_judge[name]} of {EXPECTED_FILES} labelled")
    total = f"Labelled {result.labelled} of {TOTAL_QUESTIONS} questions."
    if result.complete:
        total += " Run python -m evals.validate_judges next."
    print(total)
    return 0 if result.complete else 1


def _port(value: str) -> int:
    # Digits only: int() would also take "+80", " 80" or "8_0".
    if DIGITS.fullmatch(value) is None or not 1 <= int(value) <= 65535:
        raise argparse.ArgumentTypeError("must be a whole number from 1 to 65535")
    return int(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.label",
        description="Hand-label the judge transcripts on a local page at 127.0.0.1.",
    )
    parser.add_argument("--port", type=_port, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}")
    parser.add_argument(
        "--check",
        action="store_true",
        help="print how many questions are labelled and exit 0 only when all are",
    )
    return parser


def _serve(port: int, folder: Path) -> int:
    try:
        server = make_server(port, folder)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            print(f"Port {port} is in use; choose another with --port.", file=sys.stderr)
        else:
            print(f"Cannot listen on port {port}: {error.strerror}", file=sys.stderr)
        return 2
    except ValueError as error:  # a judge prompt without its question line
        print(f"Cannot start: {error}", file=sys.stderr)
        return 2
    print(f"Labelling page: http://{HOST}:{server.port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.check:
        return check(LABELLING_DIR)
    return _serve(args.port, LABELLING_DIR)


if __name__ == "__main__":
    sys.exit(main())
