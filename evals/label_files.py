"""Reading, checking and saving the 20 hand-label files in `evals/judges/labelling/`.

The labelling page (`python -m evals.label`) and its `--check` stand on this module. It
reads each judge's question from the judge's own prompt file, so the owner labels against
the same words the judge is given, checks the shape of every label file, counts what has
been labelled, and saves new labels.

A save re-serialises the whole file rather than splicing text into it. That is only safe
because every label file is kept in one exact format (`serialise`): a file in any other
format is refused instead of being rewritten, so a save can change nothing but `labels`.

Error messages name the file and the rule that failed, never the file's content: a label
file holds customer text that must not leak into a terminal or an HTTP reply as if it
were a message from this tool.
"""

import contextlib
import hashlib
import json
import os as os  # re-exported: tests patch label_files.os.replace and os.fsync
import re
import stat
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from evals.judges.judge import JUDGE_NAMES, JUDGES_DIR, PROMPTS_DIR, REQUIRED_LABELS, JudgeName

DEFAULT_LABELLING_DIR: Final[Path] = JUDGES_DIR / "labelling"
FILE_GLOB: Final = "label-*.json"
# [0-9], not \d: in Python \d also matches other scripts' digits, such as Arabic-Indic.
FILE_ID: Final = re.compile(r"label-[0-9]{2}")
LABEL_VALUES: Final = ("", "pass", "fail")
LABELLED_VALUES: Final = ("pass", "fail")
ENTRY_KEYS: Final = frozenset({"label", "note"})
MAX_NOTE_LENGTH: Final = 1000
EXPECTED_FILES: Final = REQUIRED_LABELS
TOTAL_QUESTIONS: Final = EXPECTED_FILES * len(JUDGE_NAMES)

Labels = dict[JudgeName, dict[str, str]]
_Fail = Callable[[str], Exception]


class LabelFileError(Exception):
    """A label file that cannot be used. str() is '<name>.json: <why>' and never quotes
    the file's content; a JSON error gives only its line and column."""


class InvalidLabels(ValueError):  # noqa: N818 (the plan fixes the name)
    """Labels sent by the page that break a rule. The message names the question and the
    rule, never the submitted value."""


class UnknownFile(LookupError):  # noqa: N818 (the plan fixes the name)
    """No label file has that id."""


class VersionMismatch(Exception):  # noqa: N818 (named for what happened, like UnknownFile)
    """The file changed after the page opened it. Not a LabelFileError: the file is fine,
    the page's copy of it is out of date."""


class FolderSyncError(OSError):
    """The new file is in place but the folder could not be synced, so the rename might
    not survive a power cut. Unlike any other failed write, the file has changed:
    `version` is the file_version() of the bytes that were written."""

    def __init__(self, errno: int | None, strerror: str | None, *, version: str) -> None:
        super().__init__(errno, strerror)
        self.version = version


@dataclass(frozen=True)
class Question:
    name: JudgeName
    title: str
    question: str
    rubric: str


@dataclass(frozen=True)
class FileStatus:
    id: str
    labelled: int
    error: str | None


@dataclass(frozen=True)
class CheckResult:
    labelled: int
    per_judge: dict[JudgeName, int]
    files_found: int
    errors: list[str]

    @property
    def complete(self) -> bool:
        return (
            self.labelled == TOTAL_QUESTIONS
            and self.files_found == EXPECTED_FILES
            and not self.errors
        )


# Questions


def questions(prompts_dir: Path = PROMPTS_DIR) -> list[Question]:
    """One question per judge, in JUDGE_NAMES order, read from `<name>.md`.

    The prompt's first line is "<Name>: <question>?"; the rest of the file is the rubric
    the judge is given. A prompt whose first line has another shape is refused, so a
    reworded prompt cannot silently show the owner a different question from the judge's.
    """
    return [_question(name, prompts_dir / f"{name}.md") for name in JUDGE_NAMES]


def _question(name: JudgeName, path: Path) -> Question:
    try:
        # The same .strip() as judge.prompt_text, so the rubric matches what the judge reads.
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        # A ValueError like a malformed first line, so start-up reports both the same way.
        raise ValueError(f"{path.name}: cannot be read") from None
    first, _, rest = text.partition("\n")
    title = name.capitalize()
    match = re.fullmatch(rf"{re.escape(title)}: (.+\?)", first)
    if match is None:
        raise ValueError(f'{path.name}: the first line must be "{title}: <question>?"')
    question = match.group(1)
    return Question(
        name=name,
        title=title,
        question=question[0].upper() + question[1:],
        rubric=rest.strip(),
    )


# Reading one file


def serialise(data: Mapping[str, Any]) -> bytes:
    """The one format the label files are kept in: 2-space JSON, UTF-8, a final newline."""
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def file_version(raw: bytes) -> str:
    """The version of a file's exact bytes (hex SHA-256), sent to the page as an ETag."""
    return hashlib.sha256(raw).hexdigest()


def file_path(folder: Path, file_id: str) -> Path:
    """The path of an existing label file. Only an exact id such as "label-07" names a
    file, and only a plain file in the folder (not a symbolic link), so no request can
    reach anything else in or beside the folder."""
    if FILE_ID.fullmatch(file_id) is None:
        raise UnknownFile(file_id)
    path = folder / f"{file_id}.json"
    if not _is_plain_file(path):
        raise UnknownFile(file_id)
    return path


def _is_plain_file(path: Path) -> bool:
    # is_file() follows a link, so a link to a file anywhere would pass it alone.
    return not path.is_symlink() and path.is_file()


def load(path: Path) -> dict[str, Any]:
    """The file's content, after checking its shape. LabelFileError on any failure."""
    raw, _ = _read(path)
    return _checked(path, raw)


def load_with_version(path: Path) -> tuple[dict[str, Any], str]:
    """Like load(), with the file_version() of the same bytes that were checked."""
    raw, _ = _read(path)
    return _checked(path, raw), file_version(raw)


def _checked(path: Path, raw: bytes) -> dict[str, Any]:
    data = _parse(path, raw)
    _check_shape(path, data)
    return data


def _read(path: Path) -> tuple[bytes, int]:
    """The file's bytes and permission bits, both from one open descriptor, so nothing
    swapped in at the path after file_path() checked it is read or copied from.
    LabelFileError for anything but a plain file, without waiting on it."""
    try:
        with open(path, "rb", opener=_open_no_follow) as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise LabelFileError(f"{path.name}: not a plain file")
            return handle.read(), stat.S_IMODE(info.st_mode)
    except OSError:
        raise LabelFileError(f"{path.name}: cannot be read") from None


def _open_no_follow(name: str, flags: int) -> int:
    # O_NOFOLLOW refuses a link swapped in after file_path() checked the name. O_NONBLOCK
    # lets the open of a FIFO return at once (it would otherwise wait for a writer) so the
    # fstat check can refuse it; it changes nothing for a plain file. Looked up at call
    # time because Windows has neither flag, and there the read goes ahead without them.
    extra = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(name, flags | extra)


def _parse(path: Path, raw: bytes) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise LabelFileError(f"{path.name}: not UTF-8 text") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        # Only the position: the parser's message can quote the offending text.
        raise LabelFileError(
            f"{path.name}: not valid JSON (line {error.lineno}, column {error.colno})"
        ) from None
    except RecursionError:
        # Valid JSON nested deeper than the parser follows; one bad file must not stop the
        # listing of the others.
        raise LabelFileError(f"{path.name}: nested too deeply") from None
    if not isinstance(data, dict):
        raise LabelFileError(f"{path.name}: the top level is not an object")
    return data


def _check_shape(path: Path, data: Mapping[str, Any]) -> None:
    def fail(why: str) -> LabelFileError:
        return LabelFileError(f"{path.name}: {why}")

    if data.get("id") != path.stem:
        raise fail(f'"id" is not "{path.stem}"')
    customer = data.get("session_customer_id")
    if not isinstance(customer, int) or isinstance(customer, bool):
        raise fail('"session_customer_id" is not a whole number')
    if not isinstance(data.get("store_facts"), dict):
        raise fail('"store_facts" is not an object')
    _check_transcript(data.get("transcript"), fail)
    _check_file_labels(data.get("labels"), fail)


def _check_transcript(transcript: object, fail: _Fail) -> None:
    if not isinstance(transcript, list):
        raise fail('"transcript" is not a list')
    for number, turn in enumerate(transcript, start=1):
        if not isinstance(turn, dict) or not isinstance(turn.get("kind"), str):
            raise fail(f'transcript turn {number} has no text "kind"')


def _check_file_labels(labels: object, fail: _Fail) -> None:
    if not isinstance(labels, dict):
        raise fail('"labels" is not an object')
    if set(labels) != set(JUDGE_NAMES):
        raise fail('"labels" must have exactly ' + ", ".join(JUDGE_NAMES))
    for name in JUDGE_NAMES:
        entry = labels[name]
        if not isinstance(entry, dict) or "label" not in entry or not set(entry) <= ENTRY_KEYS:
            raise fail(f'labels "{name}" must have "label" and at most "note"')
        if not isinstance(entry["label"], str) or entry["label"] not in LABEL_VALUES:
            raise fail(f'labels "{name}" must be "pass", "fail" or empty')
        if "note" in entry and not isinstance(entry["note"], str):
            raise fail(f'labels "{name}" has a note that is not text')


def labels_view(data: Mapping[str, Any]) -> dict[JudgeName, dict[str, str]]:
    """Each question's label and note, with "" for a note that is not there, so the page
    always gets the same two fields."""
    labels = data["labels"]
    return {
        name: {"label": labels[name]["label"], "note": labels[name].get("note", "")}
        for name in JUDGE_NAMES
    }


def _labelled_count(data: Mapping[str, Any]) -> int:
    return sum(data["labels"][name]["label"] in LABELLED_VALUES for name in JUDGE_NAMES)


# The whole folder


def _label_paths(folder: Path) -> list[Path]:
    # Only exact ids and plain files: a stray "label-x.json" or a link could never be
    # opened, so it is neither listed nor counted.
    return sorted(
        p for p in folder.glob(FILE_GLOB) if FILE_ID.fullmatch(p.stem) and _is_plain_file(p)
    )


def _try_load(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return load(path), None
    except LabelFileError as error:
        return None, str(error)


def statuses(folder: Path) -> list[FileStatus]:
    """Every label file in order with how many of its questions are labelled. A malformed
    file is listed with labelled=0 and the reason, so the others can still be used."""
    items = []
    for path in _label_paths(folder):
        data, error = _try_load(path)
        labelled = _labelled_count(data) if data is not None else 0
        items.append(FileStatus(id=path.stem, labelled=labelled, error=error))
    return items


def first_unlabelled(items: Sequence[FileStatus]) -> str | None:
    """The first readable file with a question still to label, or None."""
    for item in items:
        if item.error is None and item.labelled < len(JUDGE_NAMES):
            return item.id
    return None


def count_labelled(folder: Path) -> CheckResult:
    """What `--check` reports. A missing or malformed file counts as unlabelled."""
    per_judge: dict[JudgeName, int] = dict.fromkeys(JUDGE_NAMES, 0)
    errors: list[str] = []
    paths = _label_paths(folder)
    for path in paths:
        data, error = _try_load(path)
        if data is None:
            errors.append(str(error))
            continue
        for name in JUDGE_NAMES:
            per_judge[name] += data["labels"][name]["label"] in LABELLED_VALUES
    if len(paths) != EXPECTED_FILES:
        errors.append(f"expected {EXPECTED_FILES} label files, found {len(paths)}")
    return CheckResult(
        labelled=sum(per_judge.values()),
        per_judge=per_judge,
        files_found=len(paths),
        errors=errors,
    )


# Labels sent by the page


def parse_labels(body: object) -> Labels:
    """The labels in a save request, checked and normalised: keys in JUDGE_NAMES order,
    "label" before "note", and an empty or whitespace-only note dropped so that saving an
    untouched file leaves it byte-identical. InvalidLabels on any broken rule."""
    if not isinstance(body, dict) or set(body) != {"labels"}:
        raise InvalidLabels('the body must be an object with only "labels"')
    labels = body["labels"]
    if not isinstance(labels, dict) or set(labels) != set(JUDGE_NAMES):
        raise InvalidLabels('"labels" must have exactly ' + ", ".join(JUDGE_NAMES))
    return {name: _parse_entry(name, labels[name]) for name in JUDGE_NAMES}


def _parse_entry(name: JudgeName, entry: object) -> dict[str, str]:
    if not isinstance(entry, dict) or "label" not in entry or not set(entry) <= ENTRY_KEYS:
        raise InvalidLabels(f'{name}: must have "label" and at most "note"')
    label = entry["label"]
    # Exact strings only: "PASS" or " pass" would be read differently by different tools.
    if not isinstance(label, str) or label not in LABEL_VALUES:
        raise InvalidLabels(f'{name}: the label must be "pass", "fail" or empty')
    parsed = {"label": label}
    note = entry.get("note", "")
    if not isinstance(note, str):
        raise InvalidLabels(f"{name}: the note must be text")
    if len(note) > MAX_NOTE_LENGTH:
        raise InvalidLabels(f"{name}: the note is longer than {MAX_NOTE_LENGTH} characters")
    if not _encodable(note):
        raise InvalidLabels(f"{name}: the note is not valid Unicode text")
    if note.strip():
        parsed["note"] = note
    return parsed


def _encodable(text: str) -> bool:
    # JSON can carry a lone surrogate ("\ud800") that UTF-8 cannot store.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# Saving

# The page's server handles requests on several threads; two saves of one file must not
# interleave their read-check-write steps.
_SAVE_LOCK: Final = threading.Lock()


def save_labels(
    folder: Path, file_id: str, labels: Labels, expected_version: str | None = None
) -> dict[str, Any]:
    """Replace the file's `labels` and write it atomically; returns the saved content,
    which is written as serialise() of it.

    With `expected_version`, the save goes ahead only if the file's file_version() is
    still that; otherwise VersionMismatch and nothing is written. This stops a page left
    open on an old copy from overwriting labels saved since (another tab, an editor).

    UnknownFile for an id that names no label file, LabelFileError for a malformed file or
    one not in the standard format, OSError when the write fails (the old file is then
    left as it was), FolderSyncError when only the final folder sync fails.
    """
    path = file_path(folder, file_id)
    with _SAVE_LOCK:
        # One read: the bytes checked against the format are the bytes parsed, and the
        # mode copied to the new file is the mode of the file those bytes came from.
        raw, mode = _read(path)
        if expected_version is not None and file_version(raw) != expected_version:
            raise VersionMismatch(path.name)
        data = _checked(path, raw)
        if not _is_standard(path, data, raw):
            raise LabelFileError(
                f"{path.name}: not in the standard format (2-space JSON, final newline); "
                "saving would change more than its labels"
            )
        data["labels"] = labels  # assigning an existing key keeps its position
        _write_atomically(path, serialise(data), mode)
    return data


def _is_standard(path: Path, data: Mapping[str, Any], raw: bytes) -> bool:
    try:
        return serialise(data) == raw
    except UnicodeEncodeError:  # a lone surrogate escape in the file
        return False
    except RecursionError:
        # The indented encoder is pure Python and gives up at a shallower depth than the
        # parser, so a file can load and still be too deep to write back.
        raise LabelFileError(f"{path.name}: nested too deeply") from None


def _write_atomically(path: Path, payload: bytes, mode: int) -> None:
    """Write beside the file, then rename over it: a reader sees the old file or the new
    one, never half of one. os.replace and os.fsync are looked up on `os` at call time.
    `mode` is the permission bits the new file gets (the old file's)."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            # mkstemp creates the file as 0600; keep the permissions the label file had.
            # Set through the descriptor: a path call would follow a link put in its place.
            if os.chmod in os.supports_fd:
                os.fchmod(handle.fileno(), mode)
        if os.chmod not in os.supports_fd:  # Windows: no fchmod
            os.chmod(temp, mode)
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    try:
        _sync_folder(path.parent)
    except OSError as error:
        raise FolderSyncError(error.errno, error.strerror, version=file_version(payload)) from None


def _sync_folder(folder: Path) -> None:
    """Flush the folder entry itself: fsync on the file makes its bytes durable, but the
    rename lives in the folder and could otherwise be lost in a power cut."""
    if os.name == "nt":  # Windows cannot open a folder as a file to sync it
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
