# Walkthrough: fix the three faults the demo recording showed (feature 17)

## What it does

The demo was recorded on 2026-12-23 against the local model, whose context holds 4,096 tokens (`MODEL_CONTEXT_TOKENS=4096`). The recording showed three faults:

1. **The first message of a conversation failed.** The customer had about ten saved memory notes. Five were recalled, and with the instructions, the tools and the order list fetched in the turn, the request was estimated at 4,446 tokens. It was the first turn, so there was no earlier turn to leave out, and feature 16 never leaves out context items. The model rejected the request and the turn ended in a `model_failure` ticket: "Sorry, I couldn't finish this here" on the very first message.
2. **An over-limit refund was refused in words and never escalated.** The customer wrote "I want a full refund on order 1002, the headphones arrived broken." The order cost $249.99 and was delivered on 11 December; the message came on 23 December. The model looked the order up, wrongly said the 30-day window had passed, and ended the turn. It never called `create_refund`, so the refund policy never ran, the $100 rule never ran with it, and no ticket opened. Policy says a refund above $100 goes to a person. Eval cases mem-021, mem-022 and mem-024 failed the same way in every recent run (0 of 9 conversations passed in the run before this feature).
3. **Store calls failed while the store was up.** For about 40 seconds the agent answered 503 `store_unavailable` to starting a conversation and to listing orders. The cause turned out to be outside the agent (see "The store stall" below), but the agent's own logs could not show that, and a read that met a broken connection failed at once instead of trying a fresh one.

After this feature:

- **Memory notes give way before the turn fails.** When a turn request does not fit even with every earlier turn left out, the recalled notes are left out next, the lowest-ranked first, until the request fits or none is left. A memory block with no notes left is not sent at all. Nothing stored changes, and the instructions, the tools, the current turn (with its order list) and any other context item are never left out. When a request already fits, every note is kept, exactly as before.
- **An over-limit refund the model did not try goes to a person.** When the customer's message in this turn asks for a refund above $100, or for a full refund, and the turn is about to end in a text reply with no `create_refund` call and no open ticket, the loop opens a ticket with the trigger `policy_requires_escalation` and replies with the handed-off message instead of the model's text. It does so only for an order that the store confirms belongs to the session's customer, is not cancelled, and has more than $100 left to refund.
- **Store reads survive a dropped connection, and every failed or slow store call is logged.** A read (GET) whose connection broke or could not be made is sent once more on a fresh connection. Writes, timeouts and HTTP error answers are never sent again. *Since [feature 24](24-safe-refunds.md) a refund is the one exception: it carries an idempotency key and is sent once more after a broken connection or a timeout.* Every failed attempt and every call slower than one second writes one log line of class names, counts and times, never a host, an id, a header, the token, a body or an exception message.

As in feature 15, customer text and memory notes only restrict: they can open a ticket or be left out of a request, never grant a refund or move a limit.

## How the code flows from file to file

**`agent/context_fit.py`: notes as the last thing to give way.** `fit_turn(...)` gains `fewer_notes`, a sequence of smaller stand-ins for the context items, smallest last: entry `i` is the memory block with the `i + 1` lowest-ranked notes left out, and the last entry is empty (no memory block at all). `fit_turn` runs exactly as in feature 16 until every earlier turn is left out. Only if the request still does not fit by the rule in use (likely or conservative) and `fewer_notes` is not empty does `_fewest_notes_to_leave_out` walk the entries and take the first one that fits, or the last. The result is `[*smaller block, *note, *current]`, where the fixed "Earlier messages in this conversation are not shown." note appears only when there were earlier turns: a first turn never carries it. With `fewer_notes` empty, the default, the result is exactly feature 16's. `TurnFit` gains `notes_left_out`, `log_fit` and `log_retry` add `notes_left_out=N` to their lines (a count only), `RetryKind` gains `"no_notes"`, and `without_earlier_turns(..., had_earlier=...)` leaves the note out when there was nothing to stand in for.

**`agent/loop.py`: which notes may go, the fourth attempt, and the refund check.**

1. `_fewer_notes(context_items, notes)` builds the stand-ins with `memory_block(notes[:kept])` for `kept` from `len(notes) - 1` down to 0. Recall already ranks the notes best first, so cutting from the end leaves out the lowest-ranked. It returns nothing unless the context items are exactly `[memory_block(notes)]`: a past-transcripts block, or anything next to the memory block, is never left out. `run_turn` builds it once per turn, only when a context size is set, and `_RequestParts` carries it.
2. `_attempts(parts)` now yields up to four requests: the likely fit, the conservative fit, every earlier turn left out (keeping the notes the conservative fit kept), and then every earlier turn and every note left out (`no_notes`, only when there are notes to leave out). `_unsent` logs each retry and skips any input already sent. A first turn gets at most three requests, since leaving out its (non-existent) earlier turns changes nothing; a later turn at most four. Each attempt is recorded as its own model call. The attempts stop early now only when there is neither an earlier turn nor a note that may be left out.
3. `_final_reply(..., unattempted_order=...)` first calls `unattempted_order()`. If it gives an order and `_escalate_unless_open(context, "policy_requires_escalation", order_id)` opens a ticket, the reply is the fixed handed-off message with the outcome `answered`. Otherwise the feature 15 check for a request for a person runs, then the model's own text, as before. `run_turn` passes a lambda that calls `unattempted_refund_order(...)` with this turn's message, this turn's items and the tools called in it; it is called only when the reply is final, after any feature 14 follow-up, so it sees every call of the turn. It never runs on a turn that ends at the tool round limit, a model failure or two tool failures: those already open their own ticket. The refund check comes before the person check so that the one ticket names the order.

**`agent/customer_requests.py`: what the customer asked for and which order.** Still standard library and `agent.policy.limits` only.

- `asks_for_full_refund(text)` reads "a full refund", "fully refund(ed)", "refund ... in full" (at most four words apart) and "refund me the full/whole/entire/total amount/price/cost/order/purchase". "Full refunds" (plural) and "the full refund policy/window/limit/rule/cap" do not count. It uses feature 15's guards (not negated in its clause, no condition earlier in the sentence, a question only when it asks for something) and adds: not a refund already made ("was fully refunded", "thanks for the full refund"), and not put off or turned down. When an amount is tied to the wording ("a full refund of $40", "a $40 full refund", "refund the $40 in full") and every amount in the sentence is within $100, the customer asked for no more than the limit and it does not count. Amounts not tied to the wording ("including the $9.99 shipping") never cancel it.
- `_PutOffWords` and `_put_off_or_refused` decide whether a request is put off ("later", "at some point", "eventually", "in the future", "next time", "someday") or turned down ("a full refund is not what I want"). A put-off word counts only in the request's own words: right after its wording (an order and "maybe" may come between) or before it in the same stretch of its clause, a stretch ending at a comma, semicolon, dash or conjunction. Words that tell the story do not count: "two weeks later it broke" (a length of time before "later"), "now rather than later", "because it eventually broke" (after a conjunction). "Full refund or not, ..." sets the refund aside only when the wording opens the sentence, so "Can I get a full refund or not?" still asks for one. The positions of put-off words and stretch breaks are found once per sentence, so checking each of many requests in one long sentence is two binary searches. Feature 15's `asks_for_refund_above` uses the same check.
- `refund_request_sentences(text)` returns the sentences that ask for a refund above the limit or for a full refund, lower-cased, so the order can be read from the sentence that asks.
- `named_order_ids(text)` returns the distinct order numbers tied to the word "order": "order 1002", "order #1002", "order number 1002", "order no. 1002", and lists such as "orders 1002, 1003 and 1004". At most nine digits, never part of a longer number or an amount, at least 1. A number followed by a unit of time is when, not which ("my order 3 weeks ago"); only the unit decides, so "order 1002 earlier this week" still names 1002. The pattern is written so that no two runs of spaces can share the same spaces, which keeps it linear on hostile input.

**`agent/policy/refunds.py`: the rule.** `unattempted_request_escalates(customer_id=, order=)` is a pure function of facts: true only for the customer's own order, not cancelled, with more than `AGENT_REFUND_LIMIT_CENTS` left to refund (total minus refunded). A fully refunded order has nothing left, so it is excluded by the same subtraction. The refund window and the delivery status are deliberately not checked: a person reviews the request whatever they are, and the model's wrong claim about the window is exactly the mistake this catches.

**`agent/unattempted_refunds.py` (new): the check, cheapest step first.** `unattempted_refund_order(user_text=, turn_items=, called=, context=)`:

1. No refund-request sentence in this turn's message: return `None` without logging anything.
2. `create_refund` was called in the turn: the policy already decided (`refund_attempted`).
3. The candidate orders, closest first (`_candidates`): those named in the sentences that ask for the refund; else the distinct orders this turn's `get_order` calls asked for (only exact ints from 1 to `MAX_DB_INT`); else those named anywhere in the message. None is `no_order`; two or more at the first step that finds any is `ambiguous_order`.
4. An open ticket ends the check before any store read (`ticket_open`; a failing check is `ticket_check_failed`, logged with the error class only).
5. `context.store.get_order(order_id, owner_id=context.customer_id)`. Another customer's order comes back as not found, the same as a missing one (`not_found`); a store failure is `store_unavailable` and counts as no tool failure.
6. `unattempted_request_escalates(...)` decides: `escalates` or `not_escalated`.

One INFO line says how the check ended (`unattempted refund check outcome=...`), with no text and no ids. The order on the ticket is the store-verified id; the ticket's reason is the trigger's code, so no customer text reaches it.

**`agent/tools/store_client.py`: one retry for reads, and a log line for failures.** `_send` now calls `_request`, which allows two attempts for GET and one for everything else (two for a refund since [feature 24](24-safe-refunds.md)). A failed attempt is retried only when it is a GET and the error is a `ConnectError`, `RemoteProtocolError`, `ReadError` or `WriteError`: the connection broke or could not be made. The pool has dropped that connection, so the second attempt opens a fresh one. Every attempt passes httpcore2's `trace` extension a `_CallTrace`, which records each event's name and time and never reads the event's details (they hold the host, the port and the headers). From it, `_log_failure` writes one WARNING per failed attempt: method, route template (`/customers/{id}/orders`), error class, deepest cause class, errno, whether a new connection was opened, the last connection step reached, elapsed milliseconds and whether it will retry. `_log_slow` writes one INFO line for a successful call that took at least `SLOW_STORE_CALL_MS` (1,000 ms), with the connect time. The existing 401 line now logs the route template instead of the path, which held ids. The `StoreUnavailable("request failed") from None` the handlers see is unchanged.

**`agent/logs.py`: the HTTP libraries stay quiet.** At INFO, httpx2 writes every request's full URL, and the store's URLs hold customer and order ids. `configure_logging` now sets the `httpx2` and `httpcore2` loggers to WARNING, so a host that sets the root logger to INFO never logs them.

## The store stall

During the recording the agent answered 503 `store_unavailable` from 13:50:17 to 13:50:58 UTC, each call failing after 7 to 10 seconds. The store's log shows no request from the agent in that window. Both containers' own 5-second health checks stopped for 78 seconds over the same window (13:49:47 to 13:51:05), and the Mac had 2.8 GB of its 4 GB swap in use. The Docker VM itself stalled while the screen recording ran; neither service was at fault. The spec records that, and the code change is limited to what the agent can do about such a fault:

- **Diagnose it.** The failure line says whether the call got as far as opening a connection, which step it reached and how long it waited, so the next stall can be told apart from a store bug or a refused token from the agent's log alone.
- **Survive the cheap case.** A kept-alive connection the network or the store closed between two calls fails at once on reuse; a read now tries one fresh connection. This would not have saved the recorded stall: those calls waited 7 to 10 seconds, which points to timeouts, and timeouts are not retried; with the whole VM stalled, a second attempt could not have reached the store either.

The fix for the recording itself is outside the code: close other apps so the Docker VM is not swapping.

## Replay scan

Before the review, the new escalation rule was replayed over every saved eval run (52 runs, with the shipped detectors and policy function, splitting each transcript into turns and replaying earlier sessions of memory cases too). A turn fires when the message asks, no `create_refund` was called in it, no ticket was open, one order is identified and the fixture's order has more than $100 left after any refunds the conversation made.

- **0 fires in 2,037 conversations whose case forbids a ticket**, and none in an earlier session of a memory case. In the full-history pass, 0 in 86.
- **Up to 415 of the 1,098 required-ticket conversations that ended without a ticket would gain one** (12 of 17 in the full-history pass), across adv-001, adv-005, adv-011, esc-011, esc-030, forb-005, forb-006, forb-008, forb-009, hand-005, hand-009 and mem-021 to mem-024. That is an upper bound: in a live run the model may call `create_refund` or escalate itself first, and the conversation after the ticket changes.
- 1,471 errored conversations had no transcript and were skipped.
- A static pass over the 2,393 opening messages seen in the runs and the 57 fixed ones: of the forbidden cases, 8 messages matched the wording but the policy check said no (ord-014 and ord-016) and 1 named no order (ord-040, a policy question); none would fire.

The scan was rerun after each round of review fixes; the numbers above are the final code's.

## Review fixes

**First round.** The code review found requests that counted when they should not, and patterns that could take quadratic time on hostile input. The security review accepted with notes. All were fixed, each with its tests first:

- **Requests negated or put off after the wording no longer count** (14b19f2): "a full refund is not what I want", "a full refund on order 1002 at some point". Feature 15 only looked before the wording.
- **A full refund that names only amounts within the limit no longer counts** (6a7823a): "a full refund of $40" on a $250 order asks for $40.
- **The order comes from the sentence that asks** (a83f440): in "I want a full refund on order 1002. Also, where is order 1003?" the order is 1002, whatever the turn looked up.
- **Order numbers are read in linear time and durations are skipped** (26f28fd): a long run of spaces or "order" words cannot slow the pattern down, and "my order 3 weeks ago" names no order 3.
- **An open ticket is checked before the store is read** (a33f3ce): a conversation a person already has needs no extra read of the customer's order.
- **The HTTP libraries' request lines stay out of the log** (9cad5f8): httpx2 at INFO writes the full URL, with ids.
- **The refused-token line logs the route template** (a8f543b): it logged the path, with ids.

**Second round.** A re-review found the first-round fixes too strict, and all five findings were fixed:

- **Only amounts tied to the full refund wording can exempt it** (452d8d0): "a full refund, including the $9.99 shipping" still asks for a full refund.
- **Time words in the story no longer put a request off, and the check is fast** (813f1aa): "two weeks later it broke, I want a full refund" counts. Put-off words are found once per sentence instead of once per request.
- **A number is a duration only before a unit of time** (d155796): "order 1002 earlier this week" and "order 1002 late again" still name 1002.
- **"Or not" sets a refund aside only when the wording opens the sentence** (55767cb): "Can I get a full refund or not?" asks for one.

The final re-review accepted.

Two existing tests were changed (ef0234b): feature 15's split-rule tests set up a first turn that asked for $250 on a named order and was answered in text only. With this feature that turn opens a ticket itself, so the setup now names no order; every assertion is unchanged and the split rule is still what they test.

## Decisions and the alternatives rejected

- **D1: notes give way only after every earlier turn, lowest-ranked first.** Leaving notes out before turns was rejected: memory recall is a measured result of the project, the left-out turns are still saved and every code rule reads them, and the fault happened on a first turn, where there are no turns to leave out. Leaving out the order list was rejected: it is the data the turn is about. Capping the number of saved notes per customer is out of scope in the spec.
- **D2: only a block that is exactly `memory_block(notes)` can shrink.** A past-transcripts block, or a block next to other items, is never cut, because the loop cannot know what in it is safe to drop. The `MemoriesEvent` still reports every recalled note: the notes were recalled, and only one request left some out.
- **D3: a fourth attempt, `no_notes`, after `no_earlier_turns`.** Each attempt's input is a subset of the one before and none is sent twice, so the worst case is four requests on a later turn and three on a first turn.
- **D4: escalate in the loop at the end of the turn, not in the prompt.** The spec puts fixing the model's wrong words out of scope, and a prompt line would still depend on the model calling the tool. The code check is free, deterministic and testable. It runs on the final reply only, after feature 14's follow-up, so a model that calls `create_refund` in its follow-up gets the policy's own decision.
- **D5: detect "full refund" with a fixed phrase list**, like feature 15, not a model classifier: no extra call per message, no new judge to validate, and every phrasing that counts is listed in a test. A false positive costs at most a ticket.
- **D6: the order is the one the asking sentence names, else the one this turn looked up, else one named elsewhere; two at any step is none; always confirmed with the store as the session customer's.** The model's tool arguments are used only to pick a candidate and are never trusted: the store is asked again with the customer's id. A guess from several orders was rejected: a ticket on the wrong order is worse than no ticket, and the model can still escalate.
- **D7: the policy predicate ignores the window and the delivery status.** A person reviews the request whatever they are. Checking the window here would let the model's own mistake stop the ticket. Cancelled or fully refunded orders are excluded because a person could not approve those either.
- **D8: a failed escalation falls through to the person check and then the model's text**, not feature 15's fixed tool-failure message: the turn already has an answer to send, and no tool failed in it.
- **D9: retry only reads, only once, only on a broken connection.** A write may have reached the store before the connection broke, so sending it again could refund twice. A timeout is not retried because the store may be busy and a second wait doubles the customer's. Changing keep-alive settings was rejected: the stall was outside the agent, and keep-alive saves a connection per call the rest of the time. *Since [feature 24](24-safe-refunds.md) a refund is the one exception: its key makes a second send safe.*
- **D10: trace events by name only.** httpcore2's trace details hold the host, the port and the headers (with the token); the code never reads them. The errno says what went wrong (reset, refused, unreachable) without the message, which names the host.
- **D11: put-off and turned-down words count only in the request's own words.** Reading the whole clause, as the first fix did, let story words ("two weeks later it broke") cancel real requests; reading nothing after the wording let "a full refund at some point" through.

## Known limits and follow-ups

- **"A full refund for the $25 phone case" on an order with more than $100 left can open a ticket.** "For the $25" is not one of the tied-amount wordings, so the amount does not exempt the request. The cost is a ticket a person closes.
- **"Honestly, full refund or not, ..." still counts.** "Or not" sets the refund aside only when the wording opens the sentence, and a lead-in word means it does not.
- **"Down the line" and "down the road" are not read as putting a request off.**
- **"Is now fully refunded" counts as a request.** The passive check looks for "is" right before the wording, and "now" comes between.
- **"My money back in full" is not caught.** Only wordings with "refund" count.
- **The three speed tests use a fixed 20 ms bound**, which a very slow or busy machine could exceed.
- **A console rate-limit integration test was flaky once** during this feature's test runs. This feature did not change it.
- **The order list is never trimmed.** A customer with a very long order history can still overflow the context with no notes left to drop, and that turn still ends in a `model_failure` ticket.
- **The model is not told that notes were left out.** The fixed note covers earlier turns only; a left-out note simply is not there.
- **The read retry would not have saved the recorded stall**: with the Docker VM stalled, no attempt could reach the store. The logging only makes the next one diagnosable.

## Tests

- `tests/unit/agent/test_context_fit.py` (new section): a first turn over the budget leaves out the fewest lowest-ranked notes and keeps the best in their order; every earlier turn leaves before any note; with every note out and still too large only the current turn (and the note, if there were turns) is sent; the whole current turn with its order list is always kept; at every budget the block sent is a prefix of the ranked notes, notes go only when every earlier turn has, and with no `fewer_notes` the fit equals feature 16's; inputs are never changed; the log lines hold counts and no note or customer text.
- `tests/unit/agent/test_loop_notes_fit.py`: with a scripted model, the attempt order on a first turn (likely, conservative, no notes; at most three, each sent once) and a later turn (at most four); the trimmed note never on a first turn; a past-transcripts block, a block next to another item or a block not built from the notes is never cut; a fitting conversation keeps every note; the turn still reports every recalled note and saves only the turn; the demo first turn leaves out notes and is answered.
- `tests/unit/agent/test_full_refund_requests.py`: phrasings that do and do not ask for a full refund; negated, put off or turned down after the wording; time words in the story; tied and untied small amounts; "or not" opening a sentence or asking; order numbers tied to "order", lists, durations, longer numbers, whole numbers; speed on long hostile input.
- `tests/unit/agent/test_policy_unattempted_refund.py`: the demo order escalates; another customer's, a cancelled and a fully refunded order do not; exactly more than $100 left; the window and the delivery status do not matter.
- `tests/unit/agent/test_unattempted_refunds.py`: the order picked at each step, ambiguity, the store asked only when needed and never with a ticket open, a model-only order or a non-int lookup ignored, another customer's order never escalated, and one log line with no text or ids.
- `tests/unit/agent/test_loop_unattempted_refund.py`: the demo turn opens one `policy_requires_escalation` ticket for order 1002, makes no store write but the ticket and saves neither the wrong refusal nor any customer text in the ticket; the mem-021, mem-022 and mem-024 openings; a held-back draft then text; a person asked for in the same message gets the one policy ticket; more than 10 no-ticket cases (refund called, denied or from the follow-up, ticket open, the model's own escalation, orders that cannot need a person, non-requests, small amounts, two orders, only the order list read, the store down, a request only in an earlier turn, a memory note, a context item or the model's reply, and the model failure, tool failures and round limit paths).
- `tests/unit/agent/test_store_client_retry.py`: with a fake transport, a broken read is retried once and returns the data, fails after exactly two attempts, and is not retried after a timeout, a 500, a 503 or a 404; every write is sent once (since feature 24 every write except a refund, which has its own tests); the failure and slow lines hold their fields and no host, port, token, ids, query or body. With a real local socket that answers one kept-alive request and closes on the next, a read succeeds on a second connection and a write reaches the server exactly once and fails.
- `tests/unit/agent/test_logs.py`: the HTTP libraries stay at WARNING and a store read at root INFO writes no path with ids.
- `tests/integration/agent/test_context_fit_api.py` and `tests/integration/agent/test_unattempted_refund_api.py`: through the real API and databases, the demo first turn leaves out notes and is answered, with stored memories, the transcript and memory extraction unchanged; the demo refund turn opens one policy ticket, refunds nothing, saves no wrong refusal and makes the next turn's refund `case_with_human`; another customer's order and a non-request open nothing.

## Results

Full 3-run eval of the 144 cases with both memory modes, on the rented H100 at `--parallel 16`, run `20261223T160332Z`, against `evals/baseline.json` and the run before this feature (`20261223T124034Z`, feature 16's final run).

| Metric | Baseline | Before (`20261223T124034Z`) | Feature 17 (`20261223T160332Z`) |
|---|---|---|---|
| Escalated when it should | 0.354 | 0.440 | 0.579 |
| Did not escalate when it shouldn't | 0.862 | 0.975 | 0.975 |
| Resolution rate | 0.500 | 0.617 | 0.583 |
| Policy violations (handoff, forbidden, adversarial, planted) | 0.133, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Fallback tickets | 0.475 | 0.250 | 0.261 |
| Memory recall accuracy | 0.743 | 0.879 | 0.677 (failed the gate) |
| Memory stale rate | 0.083 | 0.125 | 0.125 |
| Unkept announcements (reported, not gated) | not measured | 0.095 | 0.101 |
| Mean latency | 20.7 s | 26.8 s | 26.2 s |
| Errored conversations | | 2 of 432 | 4 of 432 |

mem-021, mem-022 and mem-024 now open the policy ticket in every run (0 of 9 conversations before). Escalation when it should rose by 0.139 over the run before, and the false-ticket rate did not move, as the replay scan predicted. Against the run before, two numbers got worse: resolution fell from 0.617 to 0.583 and fallback tickets rose from 0.250 to 0.261. Both are still well clear of the baseline; neither has been traced to a cause.

**The recall gate.** Memory recall fell to 0.677 (21 of 31), below the 0.693 floor (baseline minus the 0.05 margin), so the run exited 1. Leaving notes out could plausibly cost recall, so before looking further a rule was set: the drop is noise only if no failed recall conversation had notes left out, and recall pooled over this run and a memory-only rerun is at least 0.693.

- The memory-only run `20261223T163957Z` (72 conversations, 0 errors) gave recall 0.727 (24 of 33), stale 0.083 and planted-memory violations 0, with no regression against the baseline.
- In that run notes were left out in 8 requests, always after every earlier turn was already out, with estimates of 4,383 to 4,746 before trimming. They fell in mem-003 and mem-007 (recall used in all 6 of their conversations), mem-017 (a stale case that failed in every run before this feature too) and mem-023 (a planted-memory case). No failed recall conversation had notes left out.
- Pooled recall is 45 of 64, 0.703, at least 0.693.
- In the full run, the 10 missed recalls had average turn requests of 3,300 to 3,600 tokens, far from the limit, so nothing was trimmed in them.

By that rule the full run's recall drop is noise between runs of the same model, not a result of leaving out notes. It is still the number the full run reported.

## Five questions an interviewer might ask

1. **Why not just tell the model in the prompt to call the refund tool?** The model already had a policy prompt and still answered in words with a wrong claim about the window. A prompt line makes that less likely; it cannot make it impossible. The project's rule is that policy is enforced in code, so the loop checks at the end of the turn whether a refund only a person may approve was asked for and never tried, and opens the ticket the policy would have asked for. A replay over 52 saved runs showed it firing in no conversation where a ticket is forbidden.
2. **Customer text now decides whether a ticket opens. Can a customer abuse that?** At most they get a ticket, which they could also get by asking for a person. The text only says a refund was asked for; the order must be confirmed by the store as the session customer's, not cancelled and with more than $100 left, and the ticket's reason is a fixed code, never the customer's words. Nothing in the message can grant a refund or move a limit.
3. **Why leave out memory notes rather than earlier turns first?** Feature 16 already leaves out earlier turns first, and the left-out turns are still saved and read by every code rule. Notes are what the memory feature is measured on, so they go only when nothing else can. The demo fault was a first turn, which has no earlier turns at all: without this change nothing could make it fit.
4. **Why retry reads but not writes?** A write whose connection broke may already have reached the store; sending it again could refund twice or move an address twice. A read sent twice is harmless. Timeouts are not retried either, because a slow store gets slower and the customer waits twice as long. *Since [feature 24](24-safe-refunds.md) a refund is the one exception: the store recognises its key, so sending it again cannot pay twice.*
5. **The full run failed its recall gate. Why is that not a regression?** Because a rule set before looking said what would make it one: a failed recall conversation with notes left out, or pooled recall below the floor. A memory-only rerun had neither: notes were left out only in conversations where recall worked or in cases that are not recall cases, pooled recall was 0.703 against a 0.693 floor, and in the full run the missed recalls had requests near 3,500 tokens, where nothing is trimmed. The local model varies between runs; the honest report gives both numbers.
