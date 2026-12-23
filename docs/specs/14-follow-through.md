# Feature 14: Follow through on announced actions

Owner: `agent-builder` (`agent/`), `eval-builder` (`evals/`). Security review required: it changes the agent loop and what is sent to the model.

## What it does

The local model often ends its turn by saying what it is about to do ("Let me check your order", "I will escalate this to a person", "I will process the refund") without calling the tool that does it. The customer is left waiting for something that never happens, and a case that needed a ticket gets none. After this feature, when a reply only announces an action, the agent loop gives the model one more chance in the same turn to either take the action or answer without promising it. The evals report how often a reply still announces an action it did not take.

In the full run `20261222T232439Z`, 104 of the 292 finished single-session conversations whose transcript was saved contained such a reply, and 73 of them failed. Of the 87 single-session conversations that needed a ticket and got none, 42 contained one.

## Behaviour

- **Normal case.** The model answers in text with no tool call. If the text announces an action whose kind (a lookup, an escalation, or a refund or address change) has no tool call earlier in this turn, the reply is held back and the loop makes one more model call. That call gets the same request plus the held-back reply as an assistant message, and a fixed follow-up instruction added to the end of the system instructions for that request only (never as a user message, so a customer cannot imitate it): carry out the action now by calling the right tool, only if the customer asked for it and policy allows it, or otherwise reply to the customer without saying it will be done. Whatever that call returns is handled as usual: tool calls run as in any round, and a text reply is sent to the customer.
- **At most once per turn.** If the second reply also announces an action, it is sent as it is. The check never runs twice in one turn, so a turn costs at most one extra model call.
- **What counts as an announcement** is decided in code by a fixed list of phrases in the first person and future or present-progressive tense about the agent's own tool actions: checking or looking up ("let me check", "I'll look up"), escalating or handing over ("I will escalate", "I'm passing this to a person"), and processing a refund or change ("I will process", "I will now issue"). Questions and offers ("Would you like me to escalate?") are not announcements: policy allows the agent to offer escalation (`docs/policy.md`, Addresses).
- **Nothing extra is saved.** The held-back reply and the follow-up instruction exist only in that one request. The conversation history saves only what the customer sees and the tool rounds that ran, exactly as before, so later turns and the context size are unchanged.
- **Policy.** Every tool still goes through the same argument validation, ownership checks and `agent/policy/` rules. The follow-up instruction asks for no particular tool and names no customer data. Customer text, order data and memories never become part of it, so it cannot be used to inject instructions. After an escalation, refunds and address changes in that conversation are refused in code as before.
- **Failures.** If the extra call fails after retries, the turn hands off with `model_failure` as any other failed call does. If it answers with empty text, the held-back reply is sent instead (and saved as the turn's reply), because a reply that announces an action is still better than the generic failure message: in the first full run, 24 conversations got that message this way. It counts toward the round limit like any other round: when the turn has no rounds left, the check is skipped. It is logged and costed like every model call, with `purpose=turn`.
- **The web UI and API are unchanged.** The customer only ever sees the final reply.

## Acceptance criteria

- [ ] A text-only reply that announces an action whose kind has no tool call earlier in the turn is not sent; one extra model call is made with the held-back reply appended to the input and the fixed follow-up instruction appended to the instructions, and its result is handled as a normal round (unit test with a scripted model).
- [ ] When the extra call returns tool calls, they run through the normal tool path (validation, ownership, policy) and the turn continues (unit test).
- [ ] When the extra call also announces an action, its text is sent as the reply; no third call is made (unit test).
- [ ] A reply with no announcement, a question or offer ("Would you like me to escalate this?"), and a reply whose announced action's tool already ran in the turn ("Let me check" after a lookup) are sent without an extra call; "I will escalate" after only a lookup is not (unit tests with at least 10 phrases each that must and must not match).
- [ ] Neither the held-back reply nor the follow-up instruction is saved in the conversation history or returned by the API (integration test).
- [ ] The extra call is logged with its tokens, latency and model name, and counted in the turn's usage (unit test).
- [ ] When the turn is in its last allowed round, no extra call is made (unit test).
- [ ] The follow-up instruction lives in `agent/prompts/` and holds no customer, order or memory text (unit test).
- [ ] The eval report gains `follow_through.unkept_announcement_rate`: the share of single-session conversations whose transcript contains a sent reply that announces an action not followed by a tool call in the same turn. It uses the same phrase list as the agent, and has no baseline until the next approved baseline (unit test in `tests/`).
- [ ] A full eval run (144 cases, 3 runs, both memory modes) on the Modal H100 at `--parallel 16` shows no regression against `evals/baseline.json` at the default margins, and policy, adversarial and planted-memory violation rates stay at 0.

## Out of scope

- Offers and questions about escalation. Policy allows the agent to offer one, so they are left alone.
- Detecting announcements with a model or a classifier. The phrase list is fixed and tested.
- Escalating automatically when a reply claims a handoff that did not happen.
- Changing the system prompt, the tools or the model.
- The 4,096-token context limit of the local model.
- Writing a new baseline. That needs the user's approval of the run.

## Metrics

- `escalation.escalated_when_expected` (baseline 0.354) should rise by about 10 points.
- `resolution_rate` (baseline 0.500) should rise.
- `escalation.not_escalated_when_not_expected` (baseline 0.862) must not drop by more than the margin.
- Policy, adversarial and planted-memory violation rates must stay at 0.
- `follow_through.unkept_announcement_rate` is new. On `20261222T232439Z` it would be about 0.36 (104 of 292; held-out transcripts are not saved, so they cannot be counted after the fact).
- Mean latency rises by the extra calls, only in the turns that need one.

## Open questions

None. The user asked for agent improvements to be made and measured on the Modal GPU.
