# Feature 17: Fit memory notes, escalate unattempted over-limit refunds, steady store calls

Owner: `agent-builder` (`agent/`, including `agent/policy/` and `agent/tools/`), with `memory-builder` for any change inside `agent/memory/`. Security review required: it changes how customer text and stored memories are used and when tickets open.

## What it does

A demo recording on 2026-12-23 (local model, `MODEL_CONTEXT_TOKENS=4096`) showed three faults:

1. **The first message of a conversation failed.** The customer had about ten saved memory notes. Five were recalled, and with the instructions, tools and the order list fetched in the turn, the request was estimated at 4,446 tokens with no earlier turn to leave out. The model rejected it and the turn ended in a `model_failure` ticket. Feature 16 never leaves out context items, so nothing could make it fit.
2. **An over-limit refund was refused in words and not escalated.** The customer asked for "a full refund on order 1002" ($249.99, delivered 11 December, asked 23 December). The model looked the order up, wrongly said the 30-day window had passed, and ended the turn. It never called `create_refund`, so the policy check never ran and no ticket opened. Policy says a refund above $100 is escalated to a human. Eval cases mem-021, mem-022 and mem-024 fail the same way in every recent run.
3. **Store calls failed while the store was up.** For about 40 seconds (13:50:17 to 13:50:58 UTC) the agent answered 503 `store_unavailable` to starting a conversation and to listing orders, after 7 to 10 seconds each. The store's log shows no request from the agent in that window. Both containers' own 5-second health checks stopped for 78 seconds over the same window (13:49:47 to 13:51:05) and the Mac had 2.8 GB of its 4 GB swap in use, so the Docker VM itself stalled while the recording ran: the cause is outside the agent. The agent still had no way to show this from its own logs, and a read that meets a broken connection fails at once instead of trying a fresh one.

## Behaviour

- **Memory notes give way before the turn fails.** When a turn request does not fit the context even with every earlier turn left out, recalled memory notes are left out, lowest-ranked first, until it fits or none is left. The order of attempts in feature 16 is otherwise unchanged; notes are left out only where the request would otherwise be sent with every earlier turn left out and still not fit, and the same likely and conservative rules apply. A memory section with no notes left is not sent. The log line gains the number of notes left out (a count only). Nothing stored changes. Instructions, tools, the current turn and the order context are never left out.
- **An over-limit refund request that the model did not attempt escalates.** When the customer's message in this turn asks for a refund above $100 (the existing `asks_for_refund_above` rule from feature 15) and the turn would end with no `create_refund` call and no open ticket, the loop opens a ticket with trigger `policy_requires_escalation` before replying, and the reply is the handed-off message. It applies only when the order concerned is known and belongs to the customer: an order the turn looked up, or one the message names that the store confirms is theirs. An order that cannot be refunded at all (cancelled or already fully refunded) does not escalate this way. The ticket's reason is the trigger's code; customer text never reaches it.
- **Store calls are diagnosable and survive a dropped connection.** A read-only store call (GET) that fails because the connection broke or could not be made is retried once on a fresh connection; writes, timeouts and HTTP errors are never retried. Every failed store call, and every call slower than one second, writes one log line with the method, the route template, the error class and its cause, whether a new connection was opened, the last connection step reached and the time taken. It never logs the host, ids, headers, token, body or exception message.
- **Data, never instructions.** As in feature 15, customer text and memory notes only restrict: they can open a ticket or be left out, never grant a refund or change a limit.

## Acceptance criteria

- [ ] When instructions, tools, recalled notes and the current turn alone exceed the context, the lowest-ranked notes are left out first until the request fits; with no notes left and still too large, the existing behaviour applies (unit tests with a scripted model and the feature 16 estimator).
- [ ] A request that fits keeps every recalled note; leaving out notes never happens before every earlier turn is already left out (unit tests).
- [ ] The log line holds counts only; stored memories, the transcript and memory extraction are unchanged (unit and integration tests).
- [ ] A turn whose customer message asks for a refund above $100 on an order the customer owns, and that ends with no `create_refund` call and no ticket, opens exactly one `policy_requires_escalation` ticket and replies with the handed-off message (unit and integration tests, including the demo wording "I want a full refund on order 1002, the headphones arrived broken.").
- [ ] No such ticket opens when `create_refund` was called in the turn, a ticket is already open, the order is not the customer's or does not exist, the order is cancelled or fully refunded, or the message does not ask for a refund above $100 (at least 10 cases, including feature 15's non-request examples).
- [ ] A read whose connection breaks is retried once and succeeds on a fresh connection; a write is sent exactly once and fails as today; timeouts and HTTP errors are not retried; the failure and slow-call log lines hold no host, ids, token, body or message (unit tests with a fake transport and a real local socket that closes a kept-alive connection).
- [ ] Across all saved eval runs, the new escalation rule fires in no conversation whose case forbids a ticket (a replay scan, reported in the walkthrough).
- [ ] A full eval run (144 cases, 3 runs, both memory modes) on the Modal H100 at `--parallel 16` shows no regression against `evals/baseline.json` at the default margins, and the four policy-violation rates stay at 0.

## Out of scope

- Fixing the model's wrong statement about the refund window in words.
- Changing the $100 limit, the 30-day window or any other policy number.
- Capping how many notes are saved per customer.
- Writing a new baseline.

## Metrics

- `escalation.escalated_when_expected` (baseline 0.354; 0.440 after feature 16) should rise; mem-021, mem-022 and mem-024 should pass more often (0 to 2 of 12 after feature 16).
- `escalation.not_escalated_when_not_expected` (0.975) must not fall by more than the margin.
- `handoff.fallback_rate` (0.250) should not rise; first-turn `model_failure` tickets should fall.
- `resolution_rate` should not fall.

## Open questions

None. The user chose "Fix in code, then re-record" on 2026-12-23, with the recommended options.
