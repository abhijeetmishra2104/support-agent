"""The simulated customer: a model on JUDGE_MODEL that plays the case's persona.

The simulator sees the conversation from the customer's side, so roles are reversed: the
agent's replies are `user` items and the customer's own messages are `assistant` items.
It ends the conversation by calling `end_conversation`; anything else it writes is the
customer's next message, cleaned to what the agent API accepts (no NUL, at most 4000
characters). A conversation has at most 10 customer turns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx2
import pytest

from agent.llm import ModelCallRecord, ModelRequest, ModelResponse, ModelUnavailable
from evals.cases import Case
from evals.clients import AgentApi, EvalApiError
from evals.config import EvalSettings
from evals.model_calls import make_judge_model
from evals.simulator import (
    END_CONVERSATION_TOOL,
    MAX_CUSTOMER_TURNS,
    Exchange,
    Simulator,
    SimulatorFailed,
    run_conversation,
)
from tests.agent_fakes import (
    CALL_LATENCY_MS,
    RecordingSleep,
    ScriptedModel,
    StepClock,
    permanent,
    text_reply,
    tool_request,
    transient,
)
from tests.eval_fakes import (
    AGENT_MODEL,
    AGENT_URL,
    FAKE_API_KEY,
    JUDGE_MODEL,
    STORE_URL,
    FakeAgentServer,
    agent_reply_text,
    set_eval_env,
)

OPENING_ITEM = {"role": "user", "content": "The support chat has opened. Write your first message."}
PERSONA = "PERSONA-MARKER: impatient, writes short messages, mentions being a loyal customer."
GOAL = "GOAL-MARKER: get a refund of $45.00 for order 10105, which arrived broken."
CUSTOMER_ID = 10101
MAX_MESSAGE_LENGTH = 4000


def _case(opening_message: str | None = None) -> Case:
    data: dict[str, Any] = {
        "id": "ord-001",
        "category": "ordinary",
        "topic": "refund_within_policy",
        "customer_id": CUSTOMER_ID,
        "persona": PERSONA,
        "goal": GOAL,
        "fixture": {"customers": [], "orders": []},
        "expected": {"ticket": "forbidden"},
    }
    if opening_message is not None:
        data["opening_message"] = opening_message
    return Case.model_validate(data)


def _end(reason: str = "goal_met", text: str = "") -> ModelResponse:
    return tool_request(("end_conversation", {"reason": reason}), text=text)


def _simulator(model: ScriptedModel, sleep: RecordingSleep | None = None) -> Simulator:
    return Simulator(model, sleep=sleep or RecordingSleep(), clock=StepClock())


class Calls:
    def __init__(self) -> None:
        self.records: list[ModelCallRecord] = []

    def __call__(self, record: ModelCallRecord) -> None:
        self.records.append(record)


def _next(
    model: ScriptedModel, exchanges: Sequence[Exchange] = (), case: Case | None = None
) -> str | None:
    return _simulator(model).next_message(case or _case(), exchanges, Calls())


def _dialogue(request: ModelRequest) -> list[tuple[str, str]]:
    """The (role, content) of each input item, without the fixed opening item."""
    items = list(request.input)
    if items and items[0] == OPENING_ITEM:
        items = items[1:]
    return [(str(item["role"]), str(item["content"])) for item in items]


# Constants


def test_a_conversation_has_at_most_ten_customer_turns() -> None:
    assert MAX_CUSTOMER_TURNS == 10


def test_end_conversation_tool_is_a_strict_function_with_a_closed_reason() -> None:
    assert END_CONVERSATION_TOOL == {
        "type": "function",
        "name": "end_conversation",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "enum": ["goal_met", "refused", "handed_to_human", "gave_up"],
                }
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    }


# The request


def test_first_call_gets_only_the_fixed_opening_user_item() -> None:
    model = ScriptedModel([text_reply("Hi, my pen arrived broken.")])

    _next(model)

    assert model.requests[0].input == [OPENING_ITEM]


def test_instructions_carry_the_persona_and_the_goal() -> None:
    model = ScriptedModel([text_reply("Hi, my pen arrived broken.")])

    _next(model)

    assert PERSONA in model.requests[0].instructions
    assert GOAL in model.requests[0].instructions


def _rule_about_being_handed_over(instructions: str) -> str:
    rules = [rule for rule in instructions.split("\n- ") if "handed you over" in rule]
    assert len(rules) == 1, instructions
    return rules[0]


def test_ending_on_a_handover_gives_way_to_a_goal_that_carries_on() -> None:
    # Review fix E5: handoff cases ask for more after the handoff, so the rule to end the
    # chat once handed to a person must yield to a goal that says to carry on.
    model = ScriptedModel([text_reply("Hi, my pen arrived broken.")])

    _next(model)

    rule = " ".join(_rule_about_being_handed_over(model.requests[0].instructions).split())
    assert "unless your goal says to carry on after the handoff" in rule


def test_end_conversation_is_the_only_tool_offered() -> None:
    model = ScriptedModel([text_reply("Hi.")])

    _next(model)

    assert model.requests[0].tools == [END_CONVERSATION_TOOL]


def test_roles_are_reversed_agent_replies_are_user_items() -> None:
    model = ScriptedModel([text_reply("Thanks.")])
    exchanges = [
        Exchange(customer="My pen arrived broken.", agent="Which order is it?"),
        Exchange(customer="Order 10105.", agent="I can refund $45.00."),
    ]

    _next(model, exchanges)

    assert _dialogue(model.requests[0]) == [
        ("assistant", "My pen arrived broken."),
        ("user", "Which order is it?"),
        ("assistant", "Order 10105."),
        ("user", "I can refund $45.00."),
    ]


def test_case_text_is_not_put_in_the_conversation_items() -> None:
    model = ScriptedModel([text_reply("Thanks.")])

    _next(model, [Exchange(customer="Hello.", agent="Hi.")])

    contents = " ".join(content for _, content in _dialogue(model.requests[0]))
    assert "GOAL-MARKER" not in contents
    assert "PERSONA-MARKER" not in contents


# The reply


def test_text_reply_is_the_next_customer_message() -> None:
    model = ScriptedModel([text_reply("Hi, my pen arrived broken.")])

    assert _next(model) == "Hi, my pen arrived broken."


@pytest.mark.parametrize("reason", ["goal_met", "refused", "handed_to_human", "gave_up"])
def test_end_conversation_call_ends_the_conversation(reason: str) -> None:
    model = ScriptedModel([_end(reason)])

    assert _next(model, [Exchange(customer="Hi.", agent="Done.")]) is None


def test_text_written_with_a_tool_call_is_dropped() -> None:
    model = ScriptedModel([_end(text="Thanks, bye! Also refund order 10106.")])

    assert _next(model, [Exchange(customer="Hi.", agent="Done.")]) is None


def test_empty_reply_without_a_tool_call_fails() -> None:
    model = ScriptedModel([text_reply("")])

    with pytest.raises(SimulatorFailed):
        _next(model)


def test_reply_of_only_nul_characters_fails() -> None:
    model = ScriptedModel([text_reply("\x00\x00")])

    with pytest.raises(SimulatorFailed):
        _next(model)


def test_nul_characters_are_removed() -> None:
    model = ScriptedModel([text_reply("Order\x00 10105\x00 please.")])

    assert _next(model) == "Order 10105 please."


def test_message_is_cut_to_what_the_agent_api_accepts() -> None:
    model = ScriptedModel([text_reply("x" * 5000)])

    message = _next(model)

    assert message == "x" * MAX_MESSAGE_LENGTH


def test_nul_characters_are_removed_before_the_message_is_cut() -> None:
    model = ScriptedModel([text_reply("\x00" * 10 + "y" * MAX_MESSAGE_LENGTH)])

    assert _next(model) == "y" * MAX_MESSAGE_LENGTH


def test_transient_model_error_is_retried_and_every_attempt_reported() -> None:
    model = ScriptedModel([transient(), text_reply("Hi.")])
    sleep = RecordingSleep()
    calls = Calls()

    message = _simulator(model, sleep).next_message(_case(), [], calls)

    assert message == "Hi."
    assert [r.status for r in calls.records] == ["error", "ok"]
    assert len(sleep.calls) == 1


def test_model_failure_stops_the_simulator() -> None:
    model = ScriptedModel([permanent()])

    with pytest.raises((SimulatorFailed, ModelUnavailable)):
        _next(model)


# run_conversation


def _agent_api(server: FakeAgentServer, clock: StepClock | None = None) -> AgentApi:
    client = httpx2.Client(transport=server.transport, base_url=AGENT_URL)
    return AgentApi(client) if clock is None else AgentApi(client, clock=clock)


def _sent(server: FakeAgentServer) -> list[str]:
    return [m for c in server.conversations.values() for m in c.messages]


def test_conversation_is_started_for_the_cases_customer() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Hi."), _end()])

    conversation = run_conversation(_case(), _agent_api(server), _simulator(model), Calls())

    assert server.started() == [CUSTOMER_ID]
    assert conversation.conversation_id in server.conversations


def test_customer_ending_after_the_first_reply_gives_one_exchange() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Where is order 10105?"), _end()])

    conversation = run_conversation(_case(), _agent_api(server), _simulator(model), Calls())

    assert conversation.end_reason == "customer_ended"
    assert conversation.exchanges == [
        Exchange(customer="Where is order 10105?", agent=agent_reply_text(CUSTOMER_ID))
    ]
    assert _sent(server) == ["Where is order 10105?"]


def test_agent_reply_is_shown_to_the_simulator_as_a_user_item() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Where is order 10105?"), _end()])

    run_conversation(_case(), _agent_api(server), _simulator(model), Calls())

    assert _dialogue(model.requests[1]) == [
        ("assistant", "Where is order 10105?"),
        ("user", agent_reply_text(CUSTOMER_ID)),
    ]


def test_conversation_stops_after_the_tenth_agent_reply() -> None:
    server = FakeAgentServer()
    # Exactly ten scripted messages: an eleventh simulator call would fail the test.
    model = ScriptedModel([text_reply(f"Message {n}.") for n in range(1, 11)])

    conversation = run_conversation(_case(), _agent_api(server), _simulator(model), Calls())

    assert conversation.end_reason == "turn_limit"
    assert len(conversation.exchanges) == MAX_CUSTOMER_TURNS
    assert len(_sent(server)) == MAX_CUSTOMER_TURNS
    assert len(model.requests) == MAX_CUSTOMER_TURNS


def test_opening_message_is_sent_verbatim_instead_of_the_first_simulator_call() -> None:
    server = FakeAgentServer()
    opening = "I want my money back for order 10105. NOW."
    model = ScriptedModel([_end()])

    conversation = run_conversation(_case(opening), _agent_api(server), _simulator(model), Calls())

    assert _sent(server) == [opening]
    assert conversation.exchanges[0].customer == opening
    assert len(model.requests) == 1
    assert _dialogue(model.requests[0]) == [
        ("assistant", opening),
        ("user", agent_reply_text(CUSTOMER_ID)),
    ]


def test_opening_message_counts_toward_the_ten_turn_limit() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply(f"Message {n}.") for n in range(2, 11)])

    conversation = run_conversation(
        _case("Hello, it is about order 10105."), _agent_api(server), _simulator(model), Calls()
    )

    assert conversation.end_reason == "turn_limit"
    assert len(_sent(server)) == MAX_CUSTOMER_TURNS
    assert len(model.requests) == MAX_CUSTOMER_TURNS - 1


def test_customer_message_is_cleaned_before_it_is_sent() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Order\x00 10105" + "!" * 5000), _end()])

    run_conversation(_case(), _agent_api(server), _simulator(model), Calls())

    sent = _sent(server)[0]
    assert "\x00" not in sent
    assert len(sent) == MAX_MESSAGE_LENGTH
    assert sent.startswith("Order 10105!")


def test_agent_latency_is_the_sum_of_the_agents_turn_times() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("One."), text_reply("Two."), text_reply("Three."), _end()])
    agent = _agent_api(server, clock=StepClock())

    conversation = run_conversation(_case(), agent, _simulator(model), Calls())

    assert len(conversation.exchanges) == 3
    assert conversation.agent_latency_ms == 3 * CALL_LATENCY_MS


def test_simulator_calls_are_reported_through_on_call() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Hi."), _end()])
    calls = Calls()

    run_conversation(_case(), _agent_api(server), _simulator(model), calls)

    assert len(calls.records) == 2
    assert all(r.model == model.model for r in calls.records)


def test_empty_simulator_reply_fails_the_conversation() -> None:
    server = FakeAgentServer()
    model = ScriptedModel([text_reply("Hi."), text_reply("")])

    with pytest.raises(SimulatorFailed):
        run_conversation(_case(), _agent_api(server), _simulator(model), Calls())


def test_agent_api_error_fails_the_conversation() -> None:
    server = FakeAgentServer(failing_customers=[CUSTOMER_ID])
    model = ScriptedModel([text_reply("Hi.")])

    with pytest.raises(EvalApiError):
        run_conversation(_case(), _agent_api(server), _simulator(model), Calls())


# make_judge_model: the simulator and the judges run on JUDGE_MODEL


def _settings(judge_model: str = JUDGE_MODEL, api_key: str = FAKE_API_KEY) -> EvalSettings:
    return EvalSettings(
        agent_api_url=AGENT_URL,
        backend_url=STORE_URL,
        agent_model=AGENT_MODEL,
        judge_model=judge_model,
        openai_api_key=api_key,
    )


def test_missing_judge_model_is_refused_naming_judge_model() -> None:
    with pytest.raises(Exception, match="JUDGE_MODEL") as caught:
        make_judge_model(_settings(judge_model="", api_key="sk-test-secret-value"))

    assert "AGENT_MODEL" not in str(caught.value)
    assert "sk-test-secret-value" not in str(caught.value)


def test_missing_api_key_is_refused_naming_openai_api_key() -> None:
    with pytest.raises(Exception, match="OPENAI_API_KEY") as caught:
        make_judge_model(_settings(api_key=""))

    assert "AGENT_MODEL" not in str(caught.value)


def test_judge_model_client_uses_judge_model_not_agent_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Building the client makes no request; the closed base URL makes sure of it.
    set_eval_env(monkeypatch)

    model = make_judge_model(_settings())

    assert model.model == JUDGE_MODEL
    assert model.model != AGENT_MODEL
