"""The labelling page's markup and script, checked by reading them (feature 09).

The page is plain HTML and JavaScript with no build step and no JavaScript test runner,
so its safety rules are checked statically here, next to the server's Content Security
Policy: transcript and store text may only reach the page as text (no HTML sinks), the
markup has no inline script or style, the script talks only to the labelling API, and
nothing on the page names a judge's verdict, so labels are not anchored on the judge.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PAGE_DIR = REPO_ROOT / "evals" / "labelling_page"


def _read(name: str) -> str:
    path = PAGE_DIR / name
    if not path.is_file():
        pytest.fail(f"evals/labelling_page/{name} does not exist yet")
    return path.read_text(encoding="utf-8")


# P1: no HTML sinks or string-evaluated code

BANNED_IN_SCRIPT: dict[str, str] = {
    "innerHTML": r"\binnerHTML\b",
    "outerHTML": r"\bouterHTML\b",
    "insertAdjacentHTML": r"\binsertAdjacentHTML\b",
    "document.write": r"\bdocument\s*\.\s*write(?:ln)?\b",
    "eval(": r"\beval\s*\(",
    "new Function": r"\bnew\s+Function\b",
    "Function(": r"\bFunction\s*\(",
    "setTimeout with a string": r"\bset(?:Timeout|Interval)\s*\(\s*[\"'`]",
    "setAttribute on...": r"\bsetAttribute\s*\(\s*[\"'`]on",
    "DOMParser": r"\bDOMParser\b",
    "createContextualFragment": r"\bcreateContextualFragment\b",
    "srcdoc": r"\bsrcdoc\b",
    "javascript: URL": r"javascript\s*:",
    "ES module import": r"^\s*import\b|\bimport\s*\(",
}


@pytest.mark.parametrize("sink", list(BANNED_IN_SCRIPT))
def test_script_uses_no_html_sink_or_string_code(sink: str) -> None:
    script = _read("app.js")

    found = re.search(BANNED_IN_SCRIPT[sink], script, re.MULTILINE)

    assert found is None, f"app.js uses {sink}: {found.group(0) if found else ''}"


# P2: text goes in as text


def test_script_builds_the_page_with_create_element_and_text_content() -> None:
    script = _read("app.js")

    assert re.search(r"\bdocument\s*\.\s*createElement\s*\(", script)
    assert re.search(r"\.textContent\s*=", script)


# P3: the markup


class _Markup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.script_text: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        self._in_script = tag == "script"

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.script_text.append(data)


def _markup() -> _Markup:
    parser = _Markup()
    parser.feed(_read("index.html"))
    parser.close()
    return parser


def test_every_script_is_loaded_from_app_js_with_an_empty_body() -> None:
    markup = _markup()

    scripts = [attrs for tag, attrs in markup.tags if tag == "script"]
    assert [attrs.get("src") for attrs in scripts] == ["/app.js"]
    assert "".join(markup.script_text).strip() == ""


def test_markup_has_no_inline_style() -> None:
    markup = _markup()

    assert not [tag for tag, _ in markup.tags if tag == "style"]
    assert not [tag for tag, attrs in markup.tags if "style" in attrs]


def test_markup_has_no_event_handler_attributes() -> None:
    markup = _markup()

    handlers = [
        (tag, name) for tag, attrs in markup.tags for name in attrs if name.startswith("on")
    ]
    assert handlers == []


def test_markup_loads_only_the_page_script_and_styles() -> None:
    markup = _markup()

    references = {
        value
        for _, attrs in markup.tags
        for name in ("src", "href", "action", "data", "poster", "formaction")
        if (value := attrs.get(name)) is not None
    }
    assert references == {"/app.js", "/style.css"}
    stylesheets = [
        attrs.get("href")
        for tag, attrs in markup.tags
        if tag == "link" and attrs.get("rel") == "stylesheet"
    ]
    assert stylesheets == ["/style.css"]


def test_markup_embeds_no_other_document() -> None:
    markup = _markup()

    embedded = {tag for tag, _ in markup.tags} & {"iframe", "frame", "object", "embed", "base"}
    assert embedded == set()


# P4: no verdicts, and only the labelling API


@pytest.mark.parametrize("name", ["app.js", "index.html"])
def test_page_never_mentions_verdicts_validation_or_results(name: str) -> None:
    text = _read(name)

    found = re.findall(r"verdict|validation|results", text, re.IGNORECASE)

    assert found == [], f"{name} mentions {sorted(set(found))}"


def test_script_fetches_only_the_labelling_api() -> None:
    script = _read("app.js")

    calls = [m.end() for m in re.finditer(r"\bfetch\s*\(", script)]

    assert calls, "app.js never calls fetch"
    for end in calls:
        argument = script[end:].lstrip()
        assert re.match(r"""["'`]/api/files(?:["'`/?]|\$\{)""", argument), argument[:60]


def test_script_uses_no_other_network_api() -> None:
    script = _read("app.js")

    for api in (r"XMLHttpRequest", r"WebSocket", r"EventSource", r"sendBeacon", r"https?://"):
        assert not re.search(api, script), api


# P5: the keyboard


def test_script_binds_the_labelling_keys() -> None:
    script = _read("app.js")

    assert re.search(r"""["']keydown["']""", script)
    for key in ("p", "f", "j", "k", "n", "Escape"):
        assert re.search(rf"""["']{key}["']""", script), key


def test_keys_are_ignored_while_typing_or_with_modifiers() -> None:
    script = _read("app.js")

    assert re.search(r"textarea", script, re.IGNORECASE)
    assert re.search(r"""["'](?:INPUT|input)["']""", script)
    assert "isComposing" in script
    for modifier in ("ctrlKey", "metaKey", "altKey"):
        assert modifier in script, modifier


# The decisions the owner made about the page (plan Q1, Q3, Q6)


def test_script_warns_before_leaving_unsaved_labels() -> None:
    script = _read("app.js")

    assert re.search(r"""["']beforeunload["']""", script)
    assert re.search(r"\bconfirm\s*\(", script)


def test_script_says_when_every_file_is_labelled() -> None:
    assert "All 20 files are labelled." in _read("app.js")


def test_script_shows_what_the_judge_is_told() -> None:
    assert "What the judge is told" in _read("app.js")


# Review fix: a save says which version of the file it was made from


def test_script_sends_if_match_when_saving() -> None:
    script = _read("app.js")

    assert re.search(r"""["']If-Match["']""", script, re.IGNORECASE)


# Re-review: a save that was written but not synced, and reloading after a stale save


def test_script_handles_a_save_that_was_written_but_not_synced() -> None:
    assert re.search(r"""["']not_synced["']""", _read("app.js"))


def test_script_warns_that_reloading_discards_the_choices_shown() -> None:
    assert "discard the choices shown" in _read("app.js")
