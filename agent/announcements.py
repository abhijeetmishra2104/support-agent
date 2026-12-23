"""Whether a reply announces an action the agent has not taken.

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

# Each verb as (base form, -ing form). "check back" is a promise to wait, not a lookup.
_VERBS: Final[Mapping[ActionKind, tuple[tuple[str, str], ...]]] = MappingProxyType(
    {
        "lookup": (
            (r"check(?!\s+back\b)", r"checking(?!\s+back\b)"),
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
            (r"pass", r"passing"),
            (r"hand", r"handing"),
            (r"forward", r"forwarding"),
            (r"transfer", r"transferring"),
            (r"refer", r"referring"),
            (r"connect\s+you", r"connecting\s+you"),
            (
                r"(?:open|create|raise)\s+(?:a|an)\s+(?:new\s+)?(?:support\s+)?(?:ticket|case)",
                r"(?:opening|creating|raising)\s+(?:a|an)\s+(?:new\s+)?(?:support\s+)?"
                r"(?:ticket|case)",
            ),
            (r"flag", r"flagging"),
        ),
        "write": (
            (r"process", r"processing"),
            (r"issue", r"issuing"),
            (r"initiate", r"initiating"),
            (r"submit", r"submitting"),
            (r"proceed", r"proceeding"),
            (r"refund", r"refunding"),
            (r"update", r"updating"),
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
