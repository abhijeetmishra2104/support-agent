"""What the model's reply text says about itself: whether it announces an action the agent
has not taken, whether it claims a handoff to a person, and whether it is broken and must
not be sent.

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


# "<tool_call>", "<|tool_call|>", "</tool_response>", "<function=get_order>". Any spacing and
# case, and with no need for the closing ">", so a cut-off tag counts too.
_TOOL_CALL_TAG: Final = re.compile(
    r"<[\s/|]*(?:tool_call|tool_response)\b|<\s*function\s*=", re.IGNORECASE
)


def holds_tool_call_tag(text: str) -> bool:
    """Whether the text holds the markup of a tool call the model server did not read."""
    return _TOOL_CALL_TAG.search(text) is not None


def is_broken_reply(text: str) -> bool:
    """Whether a text reply must not reach the customer: its first line is blank, which in
    the recorded runs meant that part of the answer was missing, or it holds a raw tool call
    tag. Leading spaces alone are harmless."""
    first_line, line_break, _ = text.partition("\n")
    return (bool(line_break) and not first_line.strip()) or holds_tool_call_tag(text)


# A reply that says the case is already with a person

_DONE_ADVERBS: Final = r"(?:(?:already|now|just|also|successfully|currently)\s+){0,2}"
_RECIPIENT: Final = (
    r"(?:person|human|agent|representative|manager|supervisor|specialist|reviewer|colleague"
    r"|someone|team|staff)\b"
)
# At most three words between "to" and the recipient ("our customer support team"). A
# parcel's next stop is no handoff of the case ("passed to our delivery team"), and neither
# is an invitation ("feel free to contact our support team") or a door ("a person at
# reception").
_TO_A_PERSON: Final = (
    r"(?:to|with)\s+(?:(?!(?:delivery|shipping|warehouse|courier|carrier|contact|reach|call"
    rf"|e?mail|ask)\b)[\w-]+\s+){{0,3}}?{_RECIPIENT}(?!\s+at\b)"
)
# What the agent handed over, between the verb and "to": words of one clause. Passing on
# feedback hands over no case.
_HANDED_THING: Final = (
    r"(?:(?!(?:and|so|but|feedback|comments?|suggestions?)\b)(?:[^\s,;:\u2014\u2013]|,(?=\d))+"
    r"\s+){0,16}?"
)
_HANDED: Final = (
    r"(?:passed|handed|forwarded|transferred|referred|assigned|sent|submitted|connected)"
)
# "Your case", "this request", but not "their case": only prompt text the model recites
# speaks of the customer in the third person.
_CASE: Final = (
    r"(?:your|this|the)\s+(?:(?!(?:customer|their|previous|last|earlier)\b)[\w$.#-]+\s+){0,2}?"
    r"(?:case|conversation|request|issue|concern|complaint|matter|enquiry|inquiry|report)s?"
    r"(?:\s+\([^()]{1,40}\))?"
    # "about order 1001", "for a refund on order 1001", between the case and its verb
    r"(?:\s+(?:about|for|regarding|on|to|with)(?:\s+\S+){1,16}?)?"
)
_HAS_BEEN: Final = rf"(?:has|have|was|were)\s+{_DONE_ADVERBS}(?:been\s+)?{_DONE_ADVERBS}"
# The agent says it did it. No "I have" is needed: "I escalated this" claims as much.
_OWN_CLAIM: Final = re.compile(
    rf"\b(?:i|we)(?:'ve|\s+have)?\s+{_DONE_ADVERBS}"
    rf"(?:escalated\b|(?:opened|created|raised)\s+(?:a|an|your)\s+(?:[\w-]+\s+){{0,2}}?ticket\b"
    # "I've noted your request and escalated it"
    r"|(?:\S+\s+){1,10}?and\s+(?:have\s+)?escalated\s+(?:it|this|your)\b"
    rf"|{_HANDED}\s+{_HANDED_THING}{_TO_A_PERSON})",
    re.IGNORECASE,
)
# The same said of the case, the ticket or the customer.
_PASSIVE_CLAIM: Final = re.compile(
    rf"\b(?:has|have)\s+{_DONE_ADVERBS}been\s+{_DONE_ADVERBS}(?:reviewed\s+and\s+)?escalated\b"
    rf"|\b{_CASE}\s+{_HAS_BEEN}(?:escalated|passed|handed|forwarded|transferred|referred"
    r"|assigned)\b"
    rf"|\b(?:(?:{_CASE}|this|it|you)\s+{_HAS_BEEN}|you've\s+{_DONE_ADVERBS}been\s+)"
    rf"{_HANDED}\s+(?:on\s+|over\s+)?{_TO_A_PERSON}"
    r"|\b(?:a|your|the)\s+(?:[\w-]+\s+){0,2}?ticket(?:\s+\([^()]{1,40}\))?\s+"
    rf"{_HAS_BEEN}(?:opened|created|raised)\b"
    # "Your case is now being reviewed": nobody reviews a case that has no ticket.
    rf"|\b{_CASE}\s+(?:is|are)\s+{_DONE_ADVERBS}being\s+(?:reviewed|handled)\b"
    rf"|\b{_CASE}\s+is\s+already\s+escalated\b"
    rf"|\b(?:{_RECIPIENT}\s+is|they\s+are)\s+{_DONE_ADVERBS}(?:reviewing|handling)\s+your\b",
    re.IGNORECASE,
)
# A wait on a condition, an earlier case, or a recited rule about "the customer": none says
# that this case is with a person now.
_NOT_NOW: Final = re.compile(
    rf"{_CONDITION.pattern}"
    r"|\b(?:whether|in\s+case|the\s+customer|last\s+time|previous(?:ly)?|earlier)\b",
    re.IGNORECASE,
)
# "Your case was escalated and the ticket is now closed": nobody has it any more. Only the
# ticket or case counts, as its own statement: "to ensure it is resolved" still waits.
_CLOSED: Final = re.compile(
    r"(?:\b(?:and|but)|[,;])\s+(?:(?:the|your|this)\s+(?:\w+\s+)?(?:ticket|case)\s+)?"
    r"(?:is|was|has\s+been)\s+(?:now\s+|already\s+|since\s+)?(?:closed|resolved)\b",
    re.IGNORECASE,
)
_NEGATION: Final = re.compile(r"\b(?:no|not|never|without|cannot)\b|n't", re.IGNORECASE)
_CLAUSE_BREAK: Final = re.compile(r"[,;:\u2014\u2013]")
_STRETCH_BREAK: Final = re.compile(
    rf"{_CLAUSE_BREAK.pattern}|\b(?:and|but|so|because|since|as|while)\b", re.IGNORECASE
)


# A handoff the reply says will happen: "We'll escalate this", "I must escalate your request",
# "this will be passed to our team", "a person from our team will contact you".
_COMING_HANDOFF: Final = re.compile(
    rf"\bwe(?:'ll|\s+will)\s+{_ADVERBS}escalate\b"
    rf"|\b(?:i|we)\s+(?:need\s+to|must|have\s+to)\s+{_ADVERBS}escalate\s+(?:this|it|your)\b"
    rf"|\b(?:{_CASE}|this|it)\s+will\s+(?:now\s+)?be\s+(?:now\s+)?"
    rf"(?:escalated\b|{_HANDED}\s+(?:on\s+|over\s+)?{_TO_A_PERSON})"
    # Not "our delivery team will contact you", nor "no one from our team will".
    r"|\b(?<!one from )(?:a|an|someone|our)\s+"
    r"(?:(?!(?:delivery|shipping|warehouse|courier|carrier)\b)[\w-]+\s+){0,2}?(?:person|human|agent|representative|manager"
    r"|specialist|colleague|team)\s+(?:(?:from|on|in)\s+(?:our|the)\s+(?:\w+\s+)?team\s+)?will\s+"
    r"(?:\w+\s+)?(?:contact\s+you|reach\s+out|follow\s+up|get\s+back\s+to\s+you)\b"
    r"|\bsomeone\s+(?:from\s+our\s+(?:\w+\s+)?team\s+)?will\s+(?:contact\s+you|reach\s+out"
    r"|follow\s+up|get\s+back\s+to\s+you)\b"
    r"|\bi(?:'ll|\s+will)\s+have\s+(?:a|someone)\s+[^.,;]{0,40}?\b(?:contact|call|email)\s+you\b"
    rf"|\bi(?:'ll|\s+will)\s+{_ADVERBS}raise\s+(?:this|it)\s+{_TO_A_PERSON}",
    re.IGNORECASE,
)
# "This must be escalated to a person. I will do that now."
_WILL_DO_IT: Final = re.compile(
    r"\bi(?:'ll|\s+will)\s+(?:do|arrange)\s+(?:that|this|it|so)\b", re.IGNORECASE
)
_ESCALATION: Final = re.compile(r"\bescalat(?:e|ed|ing|ion)\b", re.IGNORECASE)
# Verbs that also move money, parcels and links, so the promise must name who gets it.
_MOVES_THINGS: Final = re.compile(
    r"\b(?:pass|hand|forward|transfer|refer)(?:r?ing)?$", re.IGNORECASE
)
# After the promise only a wait on the customer makes it conditional: "if you'd like", "once
# you confirm". "Who will contact you as soon as possible" and "once they review it" do not.
_WAITS_ON_CUSTOMER: Final = re.compile(
    r"\b(?:if|unless|please\s+confirm|let\s+me\s+know|(?:once|when|after|until)\s+(?:you|i)"
    r"|as\s+soon\s+as\s+(?!possible\b|(?:they|we)\b))\b",
    re.IGNORECASE,
)
# The reply still needs something from the customer first.
_ASKS_FIRST: Final = re.compile(
    r"\?|\bplease\s+(?:send|share|provide|tell|give|reply)\b"
    r"|\bi(?:'d|\s+would)?\s+need\s+(?:your|the)\b|\bsay\s+yes\b",
    re.IGNORECASE,
)


def promises_handoff(text: str) -> bool:
    """Whether the reply says, with no condition and nothing asked first, that the case is
    about to go to a person: "I will escalate this now"."""
    normalised = text.replace("\u2019", "'").replace("\u2018", "'")
    before = ""
    for sentence in _SENTENCE_END.split(normalised):
        if _ASKS_FIRST.search(before):
            return False
        if not sentence.rstrip().endswith("?") and _sentence_promises(sentence, before):
            return True
        before = sentence
    return False


def _sentence_promises(sentence: str, before: str) -> bool:
    named = [
        match
        for match in _PATTERNS["escalate"].finditer(sentence)
        if not _MOVES_THINGS.search(match.group())
        or re.search(_TO_A_PERSON, sentence[match.end() :], re.IGNORECASE)
    ]
    said = [*named, *_COMING_HANDOFF.finditer(sentence)]
    if _ESCALATION.search(before):
        said += _WILL_DO_IT.finditer(sentence)
    return any(_promise_stands(sentence, match) for match in said)


def _promise_stands(sentence: str, match: re.Match[str]) -> bool:
    return not (
        _NOT_NOW.search(sentence, 0, match.start())
        or _ASKS_FIRST.search(sentence, 0, match.start())
        or _WAITS_ON_CUSTOMER.search(sentence, match.end())
    )


def claims_handoff(text: str) -> bool:
    """Whether the reply says the case was already handed to a person: escalated, passed
    on, under review, or a ticket opened. An offer, a plan ("I will escalate this"), a
    question, a denial, a condition and the general policy are not claims."""
    normalised = text.replace("\u2019", "'").replace("\u2018", "'")
    return any(_sentence_claims(sentence) for sentence in _SENTENCE_END.split(normalised))


def _sentence_claims(sentence: str) -> bool:
    return any(
        _claim_stands(sentence, match, own=own)
        for pattern, own in ((_OWN_CLAIM, True), (_PASSIVE_CLAIM, False))
        for match in pattern.finditer(sentence)
    )


def _claim_stands(sentence: str, match: re.Match[str], *, own: bool) -> bool:
    return _CLOSED.search(sentence, match.end()) is None and is_asserted(sentence, match, own=own)


def is_asserted(sentence: str, match: re.Match[str], *, own: bool) -> bool:
    """Whether the matched claim is stated as done: not asked, denied or under a condition. A
    condition anywhere before a passive claim counts ("When ..., tell them the case has been
    escalated"); before the agent's own, only one in the same clause does ("When I checked,
    it was late, so I've escalated this")."""
    start = match.start()
    asked = sentence.rstrip().endswith("?") and not _CLAUSE_BREAK.search(sentence, match.end())
    if asked or _NEGATION.search(sentence, _last_break(_STRETCH_BREAK, sentence, start), start):
        return False
    condition_from = _last_break(_CLAUSE_BREAK, sentence, start) if own else 0
    return _NOT_NOW.search(sentence, condition_from, start) is None


def _last_break(pattern: re.Pattern[str], sentence: str, position: int) -> int:
    """Where the clause or stretch that holds `position` starts."""
    ends = [m.end() for m in pattern.finditer(sentence, 0, position)]
    return ends[-1] if ends else 0
