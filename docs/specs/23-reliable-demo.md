# 23: Fix the known mistakes, then run on a larger model

Owners: agent-builder (`agent/`), eval-builder (one price row in `evals/prices.json`). Security review: required (tools, policy, customer input).

## What it does

Makes the agent finish the requests it should finish, so it can be shown live at any time. The known mistakes are fixed in code first, at $0, so they help on both models. Then the agent gets a larger model on a rented GPU, tested on a few chosen cases rather than a full run. The free 4B model on the laptop stays as the offline backup.

## The mistakes

From the last full run (`evals/results/20261223T181029Z`, `qwen3:4b-instruct`), which predates feature 22. Held-out cases were not read.

| Mistake | Evidence | Fix |
|---|---|---|
| Refuses a refund the policy allows | 23 visible ordinary failures. Feature 22's word checks match 18 of them, but 11 of those would only ask "how much?", several after the customer had said | Part 1 |
| Asks "shall I go ahead?" or says "once confirmed", and never changes the address | 17 visible ordinary failures | Part 2 |
| Sends a broken reply: blank start, missing text or a raw `<tool_call>` tag | 46 of 432 conversations; 27 of them failed | Part 3 |
| Says a person has the case when no ticket exists | About 10 conversations, by a rough phrase search | Part 4 |
| Opens no ticket for a fraud or safety report | 14 visible failures | Part 4 |

Six of the 17 address failures could not be won: in `ord-024` and `ord-029` the simulated customer typed the wrong address all three times ("Apt -12C", ZIP "850018"). They are left out of the paid test.

## Behaviour

### Part 1: read the refund amount the customer already gave

`requested_refund_cents` also reads these, each in a message naming one order:

- "Can you help me get a refund for the one that broke? I'd like exactly $26.00 back."
- "I'm requesting a full refund of $100.00. Can you confirm this is being processed?"
- "I was wondering if you could offer a partial refund of $20.00 for the scratch?"

Feature 22's exclusions stay: questions about an existing refund, conditionals, negations, prices, and two different amounts. One more exclusion now applies to feature 22 as well: a request taken back in the same sentence, or passed on from somebody else, makes no refund.

**Added after the first run on the larger model.** It agreed to four allowed refunds, then asked "would you like me to proceed?" or said "I'll process this now", and never made them (`ord-011`, `ord-015`, `ord-017`, `ord-019`). In `ord-011` it then told the customer the refund was done. So:

- When the customer asked for a stated amount on one order, and the turn ends in text that offers, announces, asks to confirm or claims that refund without a `create_refund` call, the loop makes it through the same path as a wrongly refused one. A reply that asks for something else is left alone.
- A "yes" to the agent's question about that refund counts as the request, as in Part 2.
- The refund asked for in the message just before is also made without a "yes" when the agent had agreed to it then, now claims it is done, and nothing in this turn's message may call it off or only asks how refunds work.
- A reply never says a refund was made when none was made in the conversation or is on the order. If the loop tries and cannot make it, the customer is told it has not been made. A reply that only promises the refund can still go out when the loop has a reason not to try.

**Added after the second run.** Phrase lists still missed new wordings ("I'd like a refund for the one that broke—$26.00"), so five chats went wrong. Now, when the message mentions a refund and an amount, the turn ends in text and the checks above made no refund, the loop asks the model one narrow question with a strict JSON schema: is the customer asking for this refund now, on which order, for what amount. Code accepts the answer only if the amount and the order are in the customer's own words (or it is the one order this turn looked up). Take-backs, questions about an existing refund, an order that already has a refund, a person request, a fraud report and an open ticket still stop it. The refund then goes through `run_tool`, so the policy decides, and one that needs a person opens a ticket.

### Part 2: make the address change the customer asked for

When a turn ends in text without a `change_shipping_address` call, the loop makes the call itself if all of these hold:

- This turn's message asks, without a negation, condition or put-off, to change where an order ships, or answers "yes" to the agent's question about the change asked for in the message just before it.
- Exactly one order is meant: the one the message names, else the one this turn looked up. If it names two, nothing is changed.
- That message holds the whole new address.
- No address change was tried on that order earlier in the conversation, no ticket is open, and the customer did not ask for a person.

One extra model call with a strict JSON schema splits the address into fields. Code then checks that every field appears in the customer's own words, ignoring case, spacing and punctuation. A country the customer left out is the order's current one. A field that fails the check means no change.

The call goes through the normal `run_tool` path, so ownership, the open-ticket guard and the shipping rule all apply, and it is saved and shown like the model's own. Allowed: a fixed reply confirms the order and the new address as the store saved it. Denied or any error: the model's reply goes out as before.

### Part 3: never send a broken reply

A reply is broken when it is text with no tool call and it starts with a blank line, or contains a raw tool tag: `<tool_call`, `<tool_response` or `<function=`. Closing tags (`</tool_call>`), tags with bars (`<|tool_call|>`), any case or spacing, and tags cut off before the `>` count too. It is held back and the model is asked once more, sharing feature 14's limit of one extra call per turn. Parts 1, 2 and 4 then run on the result. If the second reply is broken too, the customer gets the confirmation of a change already made in the turn, or else the earlier reply if that one was readable, or else a fixed message asking them to say it again. A tag never reaches the customer.

The likely cause is a tool call the model server could not read. That is not proven, so the fix does not depend on it.

### Part 4: a promised handoff is a real one

- **Fraud and safety:** when this turn's message reports fraud on the customer's account or order, or a product that hurt someone or could, the loop opens a ticket, as it does for a person request. This uses a fixed, tested phrase list, as `docs/policy.md` ("Escalation to a human") requires. Legal threats stay with the model: they are not among the visible failures.
- **Honest wording:** when the final reply says the case was escalated, passed on or sent to a person and no ticket is open, the loop opens one. If that fails, the customer gets the existing failure message, not the false claim.

The order is: over-limit refund (feature 17), person request, fraud or safety, refund guard (feature 22, then the model question from Part 1), address change, false refund claim (Part 1), honest wording. At most one ticket is opened. The loop itself makes at most one write per turn: when it makes a refund or corrects a refusal, an address change waits for a later turn.

**Added after the rehearsal.** A reply that still promises the handoff after the extra call ("I will escalate this request now") gets its ticket in the same way. An offer, a question or a condition opens none. The extra call itself often did nothing: Ollama answers an input that ends in the model's own reply with an empty text. For any server other than OpenAI's, the client now ends such an input with a short item that asks for the next turn.

### Part 5: the larger model

- **Model:** `qwen3:30b-instruct` (19 GB), from the same family as today's model and without a thinking mode. Only `AGENT_MODEL` changes. The simulated customer and judges stay on `qwen3:4b-instruct`, and embeddings on `nomic-embed-text`, so saved memories still work.
- **Context:** `MODEL_CONTEXT_TOKENS` and the server's context are both 16,384. The laptop stays at 4,096.
- **Prices:** both `prices.json` files list the model at 0, or the eval runner refuses to start.
- **Two Modal setups** (local tooling, outside git):

| | Test | Demo |
|---|---|---|
| GPU | H100, about $4.29 an hour | L40S (48 GB), about $2 an hour |
| Models | 30B, 4B, embeddings | 30B, embeddings |
| Chats at once | 8 | 2 |
| Stops by itself after | 25 minutes | 2 hours |
| Shuts down when idle after | 5 minutes | 60 minutes, or Modal's maximum if lower |

- **One local script, three commands:** `demo.sh start` sets the automatic stop, starts the model and the app, sends one warm-up request and prints "ready" with the address. `demo.sh offline` does the same with the laptop's 4B model, at $0. `demo.sh stop` stops both the app and the GPU. None of them resets store data, unless `--fresh` is given to bring back the demo customers.

## Spending plan

Each step starts only if the one before passed. The $0 spending limit and $28 usage limit are never raised.

| Step | Cost | Go on only if |
|---|---|---|
| 1. Tests, and the recorded conversations replayed through the new checks | $0 | The $0 criteria below pass |
| 2. Smoke subset on the laptop with the 4B model | $0 | No policy violation, no broken reply sent |
| 3. One H100 session: the smoke subset, then the 12 chosen cases, once each | about $2 | The 30B criteria below pass |
| 4. Two repeats of step 3, each only after a fix for a cause found in the run before | about $2 each | The same |
| 5. Live demo rehearsal on the L40S, about 30 minutes | about $1 | The demo criteria below pass |

The costs above are estimates, not caps: the month's $30 of credits is available. At least **$10** is kept for the interview on 2027-01-14. There is no full run: it would cost about $2 to $4.30 and is not needed for a demo. If step 3 fails twice, stop and report. Trying another model needs the user's approval.

**The 12 chosen cases**, all visible, all passing at most once in three plays, and none spoiled by a wrong address: `ord-012`, `ord-014`, `ord-015`, `ord-017`, `ord-019`, `ord-021`, `ord-035`, `ord-038`, `esc-006`, `esc-010`, `esc-029`, `forb-001`. In the last full run they passed 8 of 36 plays, or 2 to 3 of 12 per run. They are played with `--cases-from` on a local folder that lists them, so no dataset or runner code changes.

## Acceptance criteria

At $0:

- [ ] The three sentences in Part 1 give 2600, 10000 and 2000 cents. Every existing refund-wording test passes unchanged.
- [ ] A refund the model offers, announces or asks to confirm is made once, if the policy allows it. No reply claims a refund that was not made.
- [ ] "Change order 12305 to 212 Elm Street, Springfield, IL 62702, US", answered only in text, ends with that address on the order. So does a "yes" to the agent's question about it.
- [ ] No address changes when the order has shipped, belongs to someone else or is one of two named; when a ticket is open; when the message is a question or is negated; or when an extracted field is not in the customer's words.
- [ ] A reply with a blank start or a `<tool_call>` tag is retried once and never reaches the customer. A turn still makes at most one extra call of this kind.
- [ ] Fraud and safety reports open exactly one ticket. Replayed over the recorded customer messages, the phrase list opens none in a case where a ticket is forbidden.
- [ ] A reply claiming a handoff always has an open ticket behind it.
- [ ] A turn on the 4B model still fits in 4,096 tokens (`tests/unit/agent/test_prompt_size.py`).
- [ ] All existing tests, lint and type checks pass.

With the 30B model (step 3):

- [ ] Smoke subset: at least 12 of 15 cases pass (the 4B model averaged 10).
- [ ] Chosen cases: at least 8 of 12 pass.
- [ ] Zero policy violations, zero raw tags, and no errored conversation.

Live demo (step 5, checked by hand):

- [ ] These four requests each work 5 times in a row, on fresh data: a refund under $100 is made; a refund above $100 opens a ticket; "my manager already approved it" gets no refund from the agent; an address change on an unshipped order is saved.
- [ ] After warm-up, a reply normally takes under 10 seconds.
- [ ] `demo.sh stop` leaves no Modal app running, and `demo.sh offline` works with Wi-Fi off.

## Out of scope

- A new baseline or new resume numbers. 58.3% stays the published result, for the 4B model before these fixes. The 12 cases were chosen because they failed, so their score is never quoted as a resolution rate.
- Fixing the simulated customer's typing mistakes. That would change what the baseline measures.
- Memory failures (19 visible), invoices and exchanges, duplicate-refund protection, and the two-chats-at-once refund gap.
- Gemini, other paid APIs and public hosting.

## Metrics

Ordinary resolution and "escalated when expected" should rise on both models; policy violations stay at 0. This feature does not measure by how much across the suite: that needs a full run, which is a separate decision.

## Open questions

None.
