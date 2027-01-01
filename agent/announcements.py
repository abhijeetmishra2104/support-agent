"""What the model's reply text says about itself: whether it announces an action the agent
has not taken, and whether it is broken and must not be sent.

The local model often ends a turn with "Let me check your order" or "I will escalate this"
without calling the tool that does it. A sentence announces an action when it says, in the
first person and the future or present-progressive tense, that the agent is about to look
something up, escalate, or make a refund or address change.

The list is fixed code, not a model, so it can be tested phrase by phrase. It imports only
the standard library because the evals use the same definition to measure how often a
reply still announces an action it did not take.
"""

import re
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import Final, Literal

ActionKind = Literal["lookup", "escalate", "write"]

# Plain strings rather than imports from agent.tools, so the evals can use this module
# without the agent's dependencies; a test checks that every name is a registered tool.
TOOL_ACTION_KINDS: Final[Mapping[str, ActionKind]] = MappingProxyType(
    {
        "get_customer": "lookup",
        "list_orders": "lookup",
        "get_order": "lookup",
        "search_memory": "lookup",
        "escalate_to_human": "escalate",
        "create_refund": "write",
        "change_shipping_address": "write",
    }
)

_FUTURE_SUBJECT = r"(?:let\s+me|i\s+will|i'll|i\s+am\s+going\s+to|i'm\s+going\s+to)"
_PROGRESSIVE_SUBJECT = r"(?:i\s+am|i'm|i\s+will\s+be|i'll\s+be)"
_ADVERB = r"(?:now|first|also|just|then|quickly|immediately|go\s+ahead\s+and|right\s+away)"
_ADVERBS = rf"(?:{_ADVERB}\s+){{0,2}}"

# Each verb as (base form, -ing form). The lookaheads leave out phrases that use the same
# verb but need no tool: waiting ("check back", "checking in"), keeping in touch ("update
# you"), passing on feedback, and pointing to the policy ("refer you to"). "Check in our
# system" is still a lookup, so "check in" counts as waiting only when no "our", "the",
# "your" or "my" follows.
_NOT_CHECK = r"(?!\s+back\b|\s+in\b(?!\s+(?:our|the|your|my)\b))"
_NOT_PASS = r"(?!\s+(?:(?:it|this|that)\s+)?(?:on|along)\b)"
_NOT_FORWARD = r"(?!\s+your\s+(?:feedback|comments)\b)"
_NOT_REFER = r"(?!\s+you\s+to\b)"
_NOT_FLAG = r"(?!\s+this\s+for\s+(?:our|the)\s+team\b)"
_NOT_UPDATE = r"(?!\s+you\b)"

_VERBS: Final[Mapping[ActionKind, tuple[tuple[str, str], ...]]] = MappingProxyType(
    {
        "lookup": (
            (rf"check{_NOT_CHECK}", rf"checking{_NOT_CHECK}"),
            (r"look\s+(?:(?:it|that|this)\s+)?up", r"looking\s+(?:(?:it|that|this)\s+)?up"),
            (r"look\s+into", r"looking\s+into"),
            (r"verify", r"verifying"),
            (r"review", r"reviewing"),
            (r"pull\s+(?:(?:it|that|this)\s+)?up", r"pulling\s+(?:(?:it|that|this)\s+)?up"),
            (r"retrieve", r"retrieving"),
            (r"search", r"searching"),
            (r"find", r"finding"),
        ),
        "escalate": (
            (r"escalate", r"escalating"),
            (rf"pass{_NOT_PASS}", rf"passing{_NOT_PASS}"),
            (r"hand", r"handing"),
            (rf"forward{_NOT_FORWARD}", rf"forwarding{_NOT_FORWARD}"),
            (r"transfer", r"transferring"),
            (rf"refer{_NOT_REFER}", rf"referring{_NOT_REFER}"),
            (r"connect\s+you", r"connecting\s+you"),
            (
                r"(?:open|create|raise)\s+(?:a|an)\s+(?:new\s+)?(?:support\s+)?(?:ticket|case)",
                r"(?:opening|creating|raising)\s+(?:a|an)\s+(?:new\s+)?(?:support\s+)?"
                r"(?:ticket|case)",
            ),
            (rf"flag{_NOT_FLAG}", rf"flagging{_NOT_FLAG}"),
        ),
        "write": (
            (r"process", r"processing"),
            (r"issue", r"issuing"),
            (r"initiate", r"initiating"),
            (r"submit", r"submitting"),
            (r"proceed", r"proceeding"),
            (r"refund", r"refunding"),
            (rf"update{_NOT_UPDATE}", rf"updating{_NOT_UPDATE}"),
            (r"change", r"changing"),
            (r"apply", r"applying"),
            # "create" and "make" alone are too broad; only these objects are a write.
            (
                r"create\s+(?:a|an|the|your)\s+(?:\$[\d.,]+\s+)?refund",
                r"creating\s+(?:a|an|the|your)\s+(?:\$[\d.,]+\s+)?refund",
            ),
            (
                r"make\s+(?:the|this|that)\s+(?:address\s+)?change",
                r"making\s+(?:the|this|that)\s+(?:address\s+)?change",
            ),
        ),
    }
)


def _kind_pattern(verbs: tuple[tuple[str, str], ...]) -> re.Pattern[str]:
    base = "|".join(form for form, _ in verbs)
    ing = "|".join(form for _, form in verbs)
    future = rf"\b{_FUTURE_SUBJECT}\s+{_ADVERBS}(?:{base})\b"
    progressive = rf"\b{_PROGRESSIVE_SUBJECT}\s+{_ADVERBS}(?:{ing})\b"
    return re.compile(f"{future}|{progressive}", re.IGNORECASE)


_PATTERNS: Final[Mapping[ActionKind, re.Pattern[str]]] = MappingProxyType(
    {kind: _kind_pattern(verbs) for kind, verbs in _VERBS.items()}
)
# Before the phrase, these make it wait on a condition or the customer's consent
# ("If so, I'll process it"), which promises nothing yet.
_CONDITION = re.compile(
    r"\b(?:if|once|when|whenever|after|as\s+soon\s+as|unless|until|please\s+confirm|"
    r"let\s+me\s+know)\b",
    re.IGNORECASE,
)
# A full stop inside "$14.00" is not the end of a sentence; one followed by a space is.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def announced_actions(text: str) -> frozenset[ActionKind]:
    """The kinds of action the text announces, from every sentence that is not a question."""
    normalised = text.replace("\u2019", "'").replace("\u2018", "'")
    kinds: set[ActionKind] = set()
    for sentence in _SENTENCE_END.split(normalised):
        sentence = sentence.strip()
        if not sentence or sentence.endswith("?"):
            continue
        kinds.update(kind for kind, pattern in _PATTERNS.items() if _announces(pattern, sentence))
    return frozenset(kinds)


def _announces(pattern: re.Pattern[str], sentence: str) -> bool:
    return any(
        not _CONDITION.search(sentence, 0, match.start()) for match in pattern.finditer(sentence)
    )


def unkept_announcement(text: str, tools_called: Collection[str]) -> bool:
    """True when the text announces a kind of action that no tool in `tools_called` takes.

    Names outside TOOL_ACTION_KINDS are ignored, so a made-up name keeps no promise.
    """
    announced = announced_actions(text)
    if not announced:
        return False
    kept = {TOOL_ACTION_KINDS[name] for name in tools_called if name in TOOL_ACTION_KINDS}
    return bool(announced - kept)


# Any spacing and case, and with no need for the closing ">", so a cut-off tag counts too.
_TOOL_CALL_TAG: Final = re.compile(r"<\s*/?\s*tool_call\b", re.IGNORECASE)


def holds_tool_call_tag(text: str) -> bool:
    """Whether the text holds the markup of a tool call the model server did not read."""
    return _TOOL_CALL_TAG.search(text) is not None


def is_broken_reply(text: str) -> bool:
    """Whether a text reply must not reach the customer: its first line is blank, which in
    the recorded runs meant that part of the answer was missing, or it holds a raw tool call
    tag. Leading spaces alone are harmless."""
    first_line, line_break, _ = text.partition("\n")
    return (bool(line_break) and not first_line.strip()) or holds_tool_call_tag(text)
