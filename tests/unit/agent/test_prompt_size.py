"""A turn for a customer without saved notes must not be larger than it was before memory.

The local model has a 4,096-token context. Feature 06 first made every no-notes turn about
169 tokens larger than on main (Ollama input tokens for the same message: 2,829 on main,
2,998 with memory), and the eval showed more context overflows as a result. Most customers
have no notes, so this request is the one that matters most.

Tests never call a model, so the size is measured with a deterministic proxy: the character
length of the instructions plus the character length of the JSON-encoded tool definitions,
for a turn with the memory tools on and no notes. Such a turn offers forget_memory but not
search_memory (pinned by the integration tests on which tools a request carries).
"""

import json
from datetime import date

from agent.prompts import build_instructions
from agent.tools import tool_definitions
from agent.tools.memory import SEARCH_MEMORY

# Main's no-notes request size before feature 06, by the same proxy: len(build_instructions(
# date(2026, 12, 14))) + len(json.dumps(tool_definitions())) on main's code (7,103 + 4,505).
MAIN_NO_NOTES_REQUEST_CHARS = 11_608
TODAY = date(2026, 12, 14)


def _no_notes_request_chars() -> int:
    instructions = build_instructions(TODAY, memory_tools=True, with_notes=False)
    tools = tool_definitions(leave_out={SEARCH_MEMORY.name})
    return len(instructions) + len(json.dumps(tools))


def test_turn_without_notes_is_no_larger_than_main_before_memory() -> None:
    size = _no_notes_request_chars()

    assert size <= MAIN_NO_NOTES_REQUEST_CHARS, (
        f"a turn without notes sends {size} characters of instructions and tool "
        f"definitions, {size - MAIN_NO_NOTES_REQUEST_CHARS} more than main's "
        f"{MAIN_NO_NOTES_REQUEST_CHARS}; on the 4,096-token local model that overflows "
        "the context more often"
    )
