"""Review fix T4: the extraction prompt asks for evidence on every candidate, and for a
promise, the store's exact words."""

from __future__ import annotations

from agent.memory.extract import extraction_prompt


def test_the_prompt_asks_for_evidence() -> None:
    assert "evidence" in extraction_prompt()


def test_the_prompt_asks_to_quote_the_stores_exact_words_for_a_promise() -> None:
    prompt = " ".join(extraction_prompt().lower().split())

    assert "exact words" in prompt
