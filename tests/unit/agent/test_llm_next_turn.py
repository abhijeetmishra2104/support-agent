"""An input that ends in the model's own reply, sent to a server other than OpenAI's.

Ollama answers such a request with nothing, so the client ends the input with a short item
that asks for the next turn. OpenAI's requests stay as they were. Driven over a mock
transport, so no real API is called.
"""

from typing import Any

import httpx2
import pytest

from agent.llm import NEXT_TURN_ITEM, ModelRequest, make_openai_model_client
from tests.unit.agent.test_llm_text_format import Recorder

OLLAMA = "http://ollama.test/v1"
ASKED: dict[str, Any] = {"role": "user", "content": "Where is order 1001?"}
DRAFT: dict[str, Any] = {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Let me check your order."}],
}
RESULT: dict[str, Any] = {"type": "function_call_output", "call_id": "c1", "output": "{}"}


def _sent(items: list[dict[str, Any]], base_url: str | None) -> Any:
    recorder = Recorder("Order 1001 was delivered.")
    client = make_openai_model_client(
        "test-key-not-real", "fake-model", httpx2.MockTransport(recorder), base_url=base_url
    )
    client.create(ModelRequest(instructions="Be helpful.", input=items, tools=[]))
    return recorder.sent_json()["input"]


def test_another_server_is_asked_for_the_next_turn_after_the_models_own_reply() -> None:
    items = [ASKED, DRAFT]

    assert _sent(items, OLLAMA) == [ASKED, DRAFT, NEXT_TURN_ITEM]
    # The caller's list is what gets saved, so it must not grow.
    assert items == [ASKED, DRAFT]


@pytest.mark.parametrize("items", [[ASKED], [ASKED, DRAFT, ASKED], [ASKED, RESULT]])
def test_any_other_input_is_sent_unchanged(items: list[dict[str, Any]]) -> None:
    assert _sent(items, OLLAMA) == items


def test_openai_gets_the_input_unchanged() -> None:
    assert _sent([ASKED, DRAFT], None) == [ASKED, DRAFT]
