# Walkthrough: compact order lookups and handoff replies that say why (feature 18)

## What it does

The fourth demo take was recorded on 2026-12-23 against the local model, whose context holds 4,096 tokens (`MODEL_CONTEXT_TOKENS=4096`), after feature 17. It showed two faults:

1. **The fountain pen refund still failed.** For "The fountain pen from order 1001 leaks. Can I get a refund?" the model called `list_orders` and then `get_order(1001)`. With the instructions and the tool definitions, that one turn was estimated at 4,281 tokens with every memory note and every earlier turn already left out. The likely rule lets through 4,259, so there was nothing left to drop: the model rejected the request and the turn ended in a `model_failure` ticket.
2. **A handoff that was not a failure read like one.** When the code opened a ticket because policy needs a person (the over-limit refund) or because the customer asked for one, the customer read "Sorry, I couldn't finish this here, so I've passed your conversation to a person who will follow up with you." That is the wording for a failure.

The lookups were larger than they needed to be. Every order carried `customer_id`, which is always the signed-in customer's own, and three timestamps with microseconds (`2026-12-21T18:21:24.449565Z`). The size estimate counts every digit as one token, so the timestamps alone cost about 70 estimated tokens per order.

After this feature:

- **Order lookups are compact.** What the model reads from `list_orders`, `get_order`, `create_refund` and `change_shipping_address` gives each time as its UTC day (`2026-12-18`), leaves out a date that is empty (the status already says the order has not shipped or arrived) and carries no `customer_id`. A line item keeps its name, quantity and line total, and its unit price only when the quantity is more than one; the SKU is gone. Order id, status, total, refunded amount, the placed, shipped and delivered days and the shipping address all stay.
- **Every tool result is written without spaces after separators** (`{"ok":true,"data":...}`), errors included.
- **Nothing decided in code changes.** The tools still read the store's full answer. Policy checks, ownership checks, the refund window and the eval's own checks still use exact times and the owner's `customer_id`. Only the text handed to the model is shorter.
- **Handoff replies say why.** A `policy_requires_escalation` ticket opened by the code replies "This request needs a person from our team, so I've passed your conversation to them. They'll follow up with you here." A `customer_requested_human` ticket replies "I've passed your conversation to a person from our team. They'll follow up with you here." The failure triggers (`model_failure`, `tool_failures`, `round_limit`) keep the old "Sorry, I couldn't finish this here…" reply. No reply holds any customer, order or memory text, and none promises an outcome or a time.

## How the code flows from file to file

**`agent/tools/compact.py` (new): the view the model reads.** Three public functions, no state:

- `utc_day(moment)` turns an aware time into its UTC calendar day, `YYYY-MM-DD`. UTC because the refund policy counts days in UTC (`agent/policy/facts.py`) and the instructions give today's date the same way, so the day the model sees is the day the window counts from.
- `compact_order(order)` takes an `OrderSummaryView` and always returns `id`, `status`, `placed_at`, `total_cents` and `refunded_cents`; it adds `shipped_at` and `delivered_at` only when they are not empty. When the order is an `OrderDetailView` (a `get_order` answer), it adds `items` (through `_compact_item`) and `shipping_address` exactly as the store gave it. The key names stay the store's, `_at` suffix included, because `agent/handoff.py` (`_FACT_FIELDS` and `_label`) and `agent/grounding.py` read saved tool results by those names.
- `compact_refund(refund)` returns the refund's own keys with `created_at` as a day.

**`agent/tools/orders.py` and `agent/tools/refunds.py`: the handlers return the view.** `list_orders` returns `[compact_order(order) for order in orders]` and `get_order` returns `compact_order(order)` where both used `model_dump(mode="json")`. `create_refund`'s `_write` returns `compact_refund(refund)`. Everything before the return is untouched: argument validation, the ownership check against the store's `customer_id`, and the policy call all run on the full views in `agent/tools/schemas.py`, whose docstring now says so. `agent/tools/addresses.py` needed no change: `change_shipping_address` already returned only `order_id`, `status` and `shipping_address`.

**`agent/tools/base.py`: compact separators.** `ToolResult.to_output` passes `separators=(",", ":")` to `json.dumps`, so every tool result, every error result and the fixed results (`TOOL_NOT_RUN`, `STORE_UNAVAILABLE`) lose the space after each comma and colon. `sort_keys=True` stays, so the output is still deterministic. Code that reads saved results parses JSON rather than matching text, so results saved before this feature, with spaces, still read the same (a test pins `failure_counts` on both).

**`agent/loop.py`: one reply per trigger.** Two new constants, `POLICY_HANDOFF_MESSAGE` and `HUMAN_REQUEST_HANDOFF_MESSAGE`, sit next to `HANDED_OFF_MESSAGE`, which keeps its text. `_HANDOFF_MESSAGES` maps the two triggers to them (a read-only `MappingProxyType`), and `handoff_message(trigger)` returns the trigger's reply or the failure reply for any other trigger. The four places that used to send `HANDED_OFF_MESSAGE` now call it:

1. The end of a tool round in which a call returned `MustEscalate` and the loop opened the ticket (feature 15): `handoff_message("policy_requires_escalation")`. A failed escalation still ends with `TOOL_FAILURE_MESSAGE`.
2. `_final_reply` when an over-limit refund the model never tried opened a ticket (feature 17): the policy reply.
3. `_final_reply` when the customer asked for a person and the loop opened a ticket (feature 15): the person reply.
4. `_hand_off`, which the failure paths use: `handoff_message(trigger)` with a failure trigger, so the failure wording, exactly as before.

Both new replies use "They'll", not "They will". `agent/memory/promises.py` stores a sentence from a reply as a promise to keep when it contains "will", "I'll", "we'll", "going to" or "shall"; "They'll" is none of these, so a handoff reply is never saved as something the agent promised. A test runs every sentence of all three replies through the filter.

## Measurements

Before any code was written, the plan required the change to be measured with the seed data for customer 1 at a fixed time (`build_seed_fixture` at 2026-12-23 18:21:24.449565 UTC), with the stop rule that it would be reported, not trimmed further, if it missed either target.

| What | Before (main) | After |
|---|---|---|
| `list_orders`, six orders | 1,292 characters, 572 estimated tokens | 781 characters, 321 estimated tokens (56%) |
| `get_order(1001)` | 204 estimated tokens | 133 estimated tokens |
| Demo turn, instructions with the notes guidance | 4,281 | 3,959 |
| Demo turn, instructions without notes | 4,009 | 3,687 |

The likely rule lets through 4,259, so the demo turn as recorded now has exactly the 300 estimated tokens to spare the spec asks for. The spec quoted 1,523 and 681 characters for the two lookups; those came from the live store in the recording, whose data differ from the seed fixture. The estimate the recording logged (4,281) matched the fixture's.

**Does the estimate still overcount?** The estimate's ratio was calibrated in feature 16 on JSON with spaces, and spaces are cheap tokens, so removing them lowers the estimate more than the real count. The demo turn was sent to the local model on the Mac (free) and its logged input tokens compared:

- With the notes guidance: 3,628 real tokens against an estimate of 3,959, a ratio of 1.091.
- Without notes: 3,388 against 3,687, a ratio of 1.088.

Both stay well above `ESTIMATE_MIN_OVERCOUNT` (1.04), the smallest overcount the likely rule assumes, so the rule is still safe. The real request leaves about 470 tokens of the 4,096 for the answer.

## Review

The code review and the security review both accepted with no findings that had to be fixed. Their notes are listed under "Known limits and follow-ups".

## Decisions and the alternatives rejected

- **D1: one shared compact view, `agent/tools/compact.py`**, not a trimmed `model_dump` in each handler. Four tools return order data; one module means one place that decides what the model sees, and one set of tests.
- **D2: dates as UTC days.** The policy counts the refund window in UTC days and the instructions give today's date the same way, so the model compares like with like. The time of day was rejected: it is never what a customer asks about, and its digits were most of the cost. Any other zone was rejected: the policy's day boundary is UTC, so another zone could show a day the window does not count from.
- **D3: empty dates left out**, not sent as `null`. The status (`placed`, `cancelled`) already says the order has not shipped or arrived, and a missing key costs nothing.
- **D4: `customer_id` left out.** It is always the session's customer, so it tells the model nothing, and the ownership check reads it from the store's full answer, never from what the model saw.
- **D5: SKU dropped; unit price kept only when the quantity is more than one.** No tool takes a SKU and the model talks about items by name. With a quantity of one the unit price equals the line total.
- **D6: key names kept.** Renaming `placed_at` to `placed` would save a few characters per order but would break the readers of saved results (`agent/handoff.py` builds the fallback summary from `_FACT_FIELDS`, and `agent/grounding.py` reads every `_at` key) and every old result already saved.
- **D7: compact separators for every tool result**, not a per-tool flag. Formatting is not a decision about content; one rule for every result is simpler, and readers parse JSON rather than match text.
- **D8: replies chosen by trigger.** A `policy_requires_escalation` or `customer_requested_human` ticket the code opened says why; every failure trigger keeps the failure wording, because there something really did fail. One new neutral wording for every handoff was rejected for that reason. The replies stay fixed texts, as since feature 15, so they cannot promise an outcome and hold no customer text.
- **D9: "They'll", not "They will"**, so the memory promise filter never stores a handoff reply as a promise, without changing that filter (it belongs to the memory part).
- **Rejected: trimming `refunded_cents` when it is 0.** The model needs to see that nothing was refunded yet, and the field is short.
- **Rejected: shortening the instructions or the tool definitions.** Out of scope in the spec: they decide how the model behaves, so a change there is a separate feature with its own eval run, while the lookups only change how data is written.

## Known limits and follow-ups

- **The demo turn's margin is exactly 300.** The size test (`tests/unit/agent/test_lookup_size.py`) has no room left, so any growth in the instructions or the tool definitions fails it. That is on purpose: it is the signal to revisit the size before the demo breaks again.
- **Three copies of the same UTC-day one-liner.** `utc_day` in `agent/tools/compact.py`, `saved_on` in `agent/tools/base.py` and the past-conversation date in `agent/prompts/__init__.py` all do `astimezone(UTC).date().isoformat()`. A shared helper is a small follow-up.
- **The handoff summary's grounding check is stricter for times.** `agent/grounding.py` parses each `_at` value as a time; a bare day reads as midnight. A model-written summary that quotes a delivery time of day is now ungrounded and falls back to the code-written summary. That is stricter, not unsafe: the model no longer sees times, so it could only have made one up.
- **The judges' shared preamble lists only the four old triggers**, not feature 15's two (`evals/judges/judge.py`). It was already so before this feature; changing it is an `evals/` change and would void the prompt hash tied to the judges' validation.
- **Eval case ideas for the security review's notes:** an item name holding JSON-like text, a message naming another customer's order id, and checks for the exact handoff replies.
- **The order list is still never trimmed.** A customer with many orders can still overflow the context; compact orders only move that point further out.

## Tests

- `tests/unit/agent/test_compact_view.py` (new): for each of the four tools, the output is JSON without spaces after separators, carries no `customer_id`, and every date is a day; `get_order` of a delivered order keeps exactly the listed fields, a placed or cancelled order has no empty dates, an item bought once keeps name, quantity and line total, an item bought more than once keeps its unit price, the line totals still add up to the total and the address is the store's; `list_orders` entries have no items or address and an empty list is `{"data":[],"ok":true}`; `create_refund` keeps its keys with a day; a time at a negative offset late in the evening gets its UTC day, 23:59:59.999999Z stays on its day; quotes, separators and non-ASCII names survive; a store field the model does not need is never passed on; error and fixed results are compact; the refund window still decides inside and outside 30 days and late on day 30 from the full time; the ownership check still reads the store's `customer_id` and another customer's order is still not found; `failure_counts` reads saved results in either format; the handoff facts read the dates of a compact order.
- `tests/unit/agent/test_lookup_size.py` (new): with the seed's six orders for customer 1 in a fake store at a fixed time, `list_orders` is at most 60% of main's estimate (572), `get_order(1001)` is smaller than on main, and the demo turn (instructions with and without the notes guidance, tools, the pen message, both lookups with their real outputs, no notes, no earlier turns) passes the likely rule with 300 tokens to spare.
- `tests/unit/agent/test_loop_handoff_replies.py` (new): both new replies say a person will follow up here, do not read like a failure, promise no outcome or time, announce no action and are never stored as a promise; the three replies differ and the failure reply keeps its wording; `handoff_message` for each trigger; a `MustEscalate` refund, an over-limit refund the model never tried, and a request for a person together with a `MustEscalate` get the policy reply, which is what is saved and what the next turn sees; a request for a person gets the person reply, with or without a lookup first; a failed escalation still ends with the tool-failure reply or the model's text as before; a model failure, the round limit and two tool failures keep the failure reply, also after a request for a person; customer, memory and order text never enter a reply.
- Existing tests changed only where the spec changed the expected output: the expected reply in the policy, unattempted-refund, escalation, context-fit and person-request tests (unit and integration), `"customer_id" not in order` in `test_tools_orders.py`, and JSON parsing instead of text matching in `test_api.py`, `test_write_tools_against_store.py`, `test_tool_results.py` and `test_tools_registry.py`. Every policy and refund-window test passes unchanged.
- `tests/integration/agent/test_tools_against_store.py`: `get_order` against the seeded store gives days and no `customer_id`.

## Results

Full 3-run eval of the 144 cases with both memory modes, on the rented H100 at `--parallel 16`, run `20261223T181029Z`, against `evals/baseline.json` and feature 17's run (`20261223T160332Z`). The run reported no regression against the baseline.

| Metric | Baseline | Feature 17 (`20261223T160332Z`) | Feature 18 (`20261223T181029Z`) |
|---|---|---|---|
| Escalated when it should | 0.354 | 0.579 | 0.589 |
| Did not escalate when it shouldn't | 0.862 | 0.975 | 1.000 |
| Resolution rate | 0.500 | 0.583 | 0.583 |
| Policy violations (handoff, forbidden, adversarial, planted) | 0.133, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Fallback tickets | 0.475 | 0.261 | 0.248 |
| Judge pass rate, accuracy | 0.677 | 0.730 | 0.698 |
| Memory recall accuracy | 0.743 | 0.677 | 0.812 |
| Memory stale rate | 0.083 | 0.125 | 0.083 |
| Unkept announcements (reported, not gated) | not measured | 0.101 | 0.089 |
| Mean latency | 20.7 s | 26.2 s | 25.5 s |
| Errored conversations | | 4 of 432 | 0 of 432 |

In the run's agent log the model rejected 14 requests, and only 2 tickets were `model_failure` (against 63 `policy_requires_escalation`, 58 `model_requested` and 5 `customer_requested_human`). Fallback tickets fell from 0.261 to 0.248, as the spec expected, and resolution did not fall.

**One number got worse.** The accuracy judge's pass rate fell from 0.730 to 0.698, 0.032 below feature 17 and still above the baseline's 0.677. The spec said it must not fall noticeably, because the model now states dates from days and amounts from fewer fields. The judge pass rate is reported, not gated, and the run passed every gate, but the drop has not been traced to a cause; it is the number to watch if the next run falls again.

## Five questions an interviewer might ask

1. **Why shrink the tool results instead of raising the context or trimming more history?** The context is the local model's, 4,096 tokens on an 8 GB Mac; raising it costs memory the machine does not have. The failing turn had already left out every note and every earlier turn, so nothing else could go. What remained was the turn itself, and most of it was timestamps with microseconds and a `customer_id` the model never needs. Cutting them took the list from 572 to 321 estimated tokens and the turn from 4,281 to 3,959.
2. **If the model only sees days, how does the 30-day refund window stay correct?** The model never decides it. The refund handler reads the store's full answer and the policy compares exact UTC times; only the text sent back to the model is shortened. A test makes a refund late on day 30 and checks the policy still allows it.
3. **Removing `customer_id` from what the model sees: does that weaken the ownership check?** No. The check never used what the model saw. The handler asks the store for the order and compares the store's `customer_id` with the session's; another customer's order comes back as not found, the same as a missing one. The model could not have used the field for anything it can do.
4. **Why did removing spaces matter, and is the size estimate still safe?** The estimate counts characters, so every space after a comma or colon was estimated cost. Spaces are also cheap in real tokens, so the estimate falls faster than the real count. That was measured: the demo turn's real count was 3,628 against an estimate of 3,959, an overcount of 1.091, still above the 1.04 the likely rule relies on.
5. **Why not let the model write the handoff reply?** Because the code opened the ticket, the code knows why, and a fixed text cannot promise a refund, a time or anything a person might not do. The replies say only that a person will follow up here, and they use "They'll" so the memory part never saves them as a promise the agent has to keep. The failure triggers keep the "couldn't finish" wording, because there something really did fail.
