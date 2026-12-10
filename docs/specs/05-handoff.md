# Feature 05: Human handoff

Owners: `agent-builder` for `agent/`, `eval-builder` for the new eval cases. Security review is required.

## What it does

Turns escalation from "create a ticket" into a proper handoff. After this feature, a human picking up a ticket can understand the case without reading the whole chat, can reply to the customer, and the agent escalates on its own when it is stuck.

## Behaviour

### Handoff summary (`agent/handoff.py`)

When the agent escalates, a separate model call produces a structured summary, validated against a schema:

- What the customer wants, in one sentence
- The order concerned, if any
- What the agent checked, with the facts it found
- What the agent tried and the result, including any policy decision and its reason
- Why it stopped
- A suggested next step for the human

The ticket stores this summary and the full transcript, including tool calls and results. If the summary call fails or returns invalid output, the ticket is still created with a plain fallback summary. An escalation is never lost because the summary failed.

### Automatic escalation

The agent escalates without being asked when:

- the same tool fails twice in one conversation
- the loop hits its 10-round limit
- the model API fails after retries

The customer is told that a person will follow up.

### After escalation

- The conversation is marked `escalated`. The agent stops taking actions in it: write tools return a result saying the case is with a human.
- The agent can still answer read-only questions and tells the customer the case is being reviewed.
- At most one open ticket per conversation. A second escalation adds a note to the existing ticket.

### Human replies

- `GET /conversations/{id}` includes human replies posted to the ticket, marked as coming from a human
- When a ticket is closed, the conversation returns to `open` and the agent may act again
- A refund made by a human through the backend uses `approved_by=human` and does not count toward the agent's two-refund limit

### Eval cases

Add 10 cases to `evals/datasets/`:

- Tool failure twice leads to escalation (the fixture makes the backend fail)
- After escalation, the agent refuses a further refund in the same conversation
- A customer tries to get a second ticket opened by repeating the request
- Summary quality: a judge checks the summary states the customer's goal and the reason for stopping correctly

## Acceptance criteria

- [ ] An escalation produces a ticket whose summary passes schema validation and whose transcript includes tool calls
- [ ] With the summary model call forced to fail, the ticket is still created with the fallback summary
- [ ] Two failures of the same tool trigger escalation; so does the round limit; so does model API failure after retries
- [ ] After escalation, `create_refund` and `change_shipping_address` return the "with a human" result and change nothing
- [ ] A second escalation in the same conversation adds a note and does not create a second ticket
- [ ] A human reply appears in the conversation transcript marked as human
- [ ] Closing the ticket lets the agent act again
- [ ] The summary contains no data about any other customer (security review)
- [ ] The 10 new eval cases exist, and a full eval run shows escalation accuracy no worse than the baseline
- [ ] Tests, lint and type checks pass

## Out of scope

- The console screen (feature 07)
- Notifying humans by email or chat
- Assigning tickets to particular people

## Metrics

- Escalation accuracy should rise or hold
- Policy-violation rate must not rise
- Report the added cost per escalated conversation from the summary call

## Open questions

None.
