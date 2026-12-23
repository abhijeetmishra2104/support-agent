# Feature 18: Compact lookups and clearer handoff replies

Owner: `agent-builder` (`agent/`, including `agent/tools/`). Security review required: it changes what tool results show the model and what customers are told at a handoff.

## What it does

A demo recording on 2026-12-23 (local model, `MODEL_CONTEXT_TOKENS=4096`, after feature 17) still failed one scenario. For "The fountain pen from order 1001 leaks. Can I get a refund?" the model called `list_orders` and then `get_order(1001)`. With the instructions and tool definitions, that single turn was estimated at 4,281 tokens with every note and every earlier turn already left out, just over the likely limit of 4,259, so the model rejected it and the turn ended in a `model_failure` ticket ("Sorry, I couldn't finish this here…").

The lookups are larger than they need to be. `list_orders` for a customer with six orders returned 1,523 characters, and `get_order` 681. Every order carries `customer_id` (always the signed-in customer's own) and three timestamps with microseconds (`2026-12-21T18:21:24.449565Z`). The estimator counts each digit as one token, so the timestamps alone cost about 70 estimated tokens per order.

The same recording showed a second problem. When the code hands a conversation to a person because policy requires it or because the customer asked for one, the customer reads "Sorry, I couldn't finish this here, so I've passed your conversation to a person…". That is the wording for a failure, and it reads like one.

## Behaviour

- **Order lookups are compact.** The order data the model sees from `list_orders`, `get_order`, `create_refund` and `change_shipping_address` gives each timestamp as a date (`YYYY-MM-DD`, UTC), leaves out a date that is empty (the status already says the order has not shipped or been delivered) and leaves out `customer_id`. Line items keep the name, quantity and line total, and the unit price when the quantity is more than one. Every other field the model needs stays: order id, status, total, refunded amount, placed, shipped and delivered dates, and the shipping address where the tool returned it. The JSON is written without spaces after separators.
- **Nothing decided in code changes.** Policy checks, ownership checks, refund windows and the eval's own checks still use the store's full data. Only the text given to the model is shorter.
- **Handoff replies say why.** When the code opens the ticket because policy requires a person (`policy_requires_escalation`), the reply says the request needs a person from the team and that they will follow up here. When the customer asked for a person (`customer_requested_human`), it says they have been passed to a person who will follow up here. Neither promises an outcome or a time. Failures (`model_failure`, `tool_failures`, `round_limit`) keep today's "Sorry, I couldn't finish this here…" reply.
- **Data, never instructions.** No customer, order or memory text enters a reply template.

## Acceptance criteria

- [ ] The tool results of `list_orders`, `get_order`, `create_refund` and `change_shipping_address` give dates as `YYYY-MM-DD`, leave out empty dates, carry no `customer_id`, keep the fields listed above, and parse as JSON (unit tests per tool).
- [ ] For the demo customer's six seeded orders, the estimated size of the `list_orders` result is at least 40% smaller than before (unit test with the seed data).
- [ ] The demo turn (current instructions and tools, the pen-refund message, `list_orders` for the six seeded orders, `get_order(1001)`, no notes, no earlier turns) fits the likely rule with at least 300 estimated tokens to spare (unit test).
- [ ] Policy decisions, ownership checks and the refund window are unchanged for the same store data (the existing policy and tool tests pass unchanged).
- [ ] A `policy_requires_escalation` handoff opened by code replies with the policy wording, a `customer_requested_human` handoff with the person wording, and every failure trigger keeps the failure wording; none contains customer text (unit tests).
- [ ] A full eval run (144 cases, 3 runs, both memory modes) on the Modal H100 at `--parallel 16` shows no regression against `evals/baseline.json` at the default margins, and the four policy-violation rates stay at 0.

## Out of scope

- Shortening the instructions or tool definitions.
- Compacting customer, ticket or memory tool results.
- Writing a new baseline.

## Metrics

- `handoff.fallback_rate` (0.261 after feature 17) should fall, through fewer `model_failure` tickets.
- `resolution_rate` (0.583) should not fall.
- `judge_pass_rate.accuracy` (0.730) must not fall noticeably: the agent must still state dates and amounts correctly from the shorter results.

## Open questions

None. The user chose "Fix, then re-record" on 2026-12-23, with the recommended options.
