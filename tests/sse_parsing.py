"""Read a server-sent event stream back into (event name, decoded JSON data) pairs."""

import json
from typing import Any

SseEvent = tuple[str, Any]


def parse_sse(body: str) -> list[SseEvent]:
    events: list[SseEvent] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name = "message"
        data: list[str] = []
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue  # blank line or keep-alive comment
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events
