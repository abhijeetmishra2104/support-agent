"""The README's demo recording and the removed `vite preview` limitation (feature 13, AC7 and
AC8).

The recording is made by hand after the feature is merged, so the README has two valid
states. Before it exists, the top of the README says "Demo recording to come" and links no
GIF. Once `docs/demo.gif` exists, it is a real GIF under 5 MB and the top of the README shows
it in place of the placeholder. Either way, the old "RECORDING PLACEHOLDER" comment is gone.
The tests for the state that does not apply are skipped.

The production stack no longer serves the UI with `vite preview`, so neither the README nor
docs/deploy.md says it does, and "What would come next" no longer asks for a production web
server.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
DEPLOY = REPO_ROOT / "docs" / "deploy.md"
DEMO_GIF = REPO_ROOT / "docs" / "demo.gif"
MAX_GIF_BYTES = 5_000_000
TOP_LINES = 15
PLACEHOLDER = "Demo recording to come"
OLD_PLACEHOLDER = "RECORDING PLACEHOLDER"
GIF_IMAGE = re.compile(r"!\[[^\]]*\]\(docs/demo\.gif\)|<img\b[^>]*\bsrc=\"docs/demo\.gif\"")
VITE_PREVIEW_CLAIM = "served by `vite preview`"

needs_gif = pytest.mark.skipif(not DEMO_GIF.exists(), reason="docs/demo.gif is not recorded yet")
needs_no_gif = pytest.mark.skipif(DEMO_GIF.exists(), reason="docs/demo.gif is recorded")


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _top() -> str:
    return "\n".join(_readme().splitlines()[:TOP_LINES])


def _section(heading: str) -> str:
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", _readme(), re.MULTILINE | re.DOTALL
    )
    assert match is not None, f"the README has no '## {heading}' section"
    return match.group(1)


# AC7: the demo recording, or its placeholder until it is recorded


def test_the_old_recording_placeholder_comment_is_gone() -> None:
    assert OLD_PLACEHOLDER not in _readme()


@needs_no_gif
def test_until_the_gif_is_recorded_the_top_of_the_readme_says_it_is_to_come() -> None:
    assert PLACEHOLDER in _top()


@needs_no_gif
def test_until_the_gif_is_recorded_the_readme_links_no_gif() -> None:
    assert "docs/demo.gif" not in _readme()


@needs_gif
def test_the_demo_gif_is_under_5_mb() -> None:
    assert DEMO_GIF.stat().st_size < MAX_GIF_BYTES


@needs_gif
def test_the_demo_gif_is_a_gif() -> None:
    with DEMO_GIF.open("rb") as file:
        header = file.read(6)

    assert header in (b"GIF87a", b"GIF89a")


@needs_gif
def test_the_top_of_the_readme_shows_the_demo_gif() -> None:
    assert GIF_IMAGE.search(_top()) is not None


@needs_gif
def test_the_placeholder_is_gone_once_the_gif_is_recorded() -> None:
    assert PLACEHOLDER not in _readme()


# AC8: the UI is no longer served by vite preview


@pytest.mark.parametrize("path", [README, DEPLOY], ids=["readme", "deploy"])
def test_the_docs_no_longer_say_the_ui_is_served_by_vite_preview(path: Path) -> None:
    assert VITE_PREVIEW_CLAIM not in path.read_text(encoding="utf-8")


def test_what_would_come_next_no_longer_asks_for_a_production_web_server() -> None:
    section = _section("What would come next").lower()

    assert "production web server" not in section
    assert "vite preview" not in section
