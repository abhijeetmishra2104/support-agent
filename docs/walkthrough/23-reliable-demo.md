# 23: Fix the known mistakes, then use a larger model

## What it does

The agent's rules were already safe: no refund or address change could break the policy. But it often failed to finish requests the policy allows, or told the customer something untrue. This feature fixes those mistakes in code, so the fixes help whichever model is used. The agent can then also run on a larger model for a live demo.

The mistakes come from the recorded conversations of the last full evaluation (the 4B model, before feature 22):

| Mistake | How often |
|---|---|
| Refused a refund the policy allows | 23 failed conversations |
| Asked "shall I go ahead?" and never changed the address | 17 failed conversations |
| Sent a broken reply: blank start, missing text or a raw `<tool_call>` tag | 46 of 432 conversations |
| Said a person had the case when no ticket existed | about 10 conversations |
| Opened no ticket for a fraud or safety report | 14 failed conversations |

The larger model then showed the opposite of the first mistake: it agreed to a refund, never made it, and once told the customer it was done.

Three terms used below:

- **Tool call:** the model's request that our code run a function, such as `create_refund`. The model only writes text; a change happens only when a tool runs.
- **Turn:** one customer message and everything done to answer it.
- **Guard:** a check in code that runs when the model has finished its answer, before the customer sees it.

## How a turn flows

1. `agent/loop.py`, `run_turn`, calls the model and runs the tools it asks for, until the model answers in text.
2. `_extra_call_reason` looks at that text. If it is broken, or announces an action nobody took ("Let me check your order"), it is held back and the model is asked once more. Both reasons share one extra call per turn. The extra call is skipped when the draft announces a refund the loop can already make itself (`_refund_is_ready`).
3. `_reply_to_send` picks the reply: the model's answer if it is usable, otherwise a fallback.
4. `_final_events` runs the checks below, in this order.

| Order | Check | If it applies |
|---|---|---|
| 1 | A refund only a person may approve, which the model never tried (feature 17) | Open a ticket |
| 2 | The customer asked for a person | Open a ticket |
| 3 | The customer reported fraud or a safety problem | Open a ticket |
| 4 | Refund asked for and not made: phrase lists first, then one question to the model | Make the refund, or correct a wrong refusal |
| 5 | Address change asked for and not made | Make the change |
| 6 | The reply claims a refund that does not exist | Replace the reply |
| 7 | The reply claims a handoff and no ticket is open | Open the ticket |

The order matters. Tickets come first because, once a case is for a person, code makes no refund or change in it, even if opening the ticket failed. If check 4 acts, check 5 waits for a later turn. Checks 6 and 7 read the model's reply only if nothing replaced it. A conversation never gets a second ticket while one is open.

Which file does what:

- `agent/customer_requests.py` reads the customer's words: amounts, order numbers, a plain yes, address requests, fraud and safety reports.
- `agent/refund_replies.py` and `agent/announcements.py` read the model's words: whether it agreed, claimed, announced or broke.
- `agent/refund_guard.py` and `agent/address_guard.py` combine the two and decide.
- `agent/refund_reader.py` asks the model about a refund request the phrase lists missed, and checks the answer.
- `agent/loop.py` carries the decision out. `_own_call` runs the tool through `run_tool`, the same path as the model's own calls, then saves it and shows it in the web UI like any other.

## How each guard works

### Refund amounts

`requested_refund_cents` finds the one amount the customer asks for. It now also reads "I'd like exactly $26.00 back", "I'm requesting a full refund of $100.00" and "I was wondering if you could offer a partial refund of $20.00". It returns nothing for a question about a refund, a condition, a negation, two different amounts, a request the same message takes back ("Actually, never mind"), or words passed on from someone else ("My ex asked you for...").

"A refund for the candle, which is $26.00" is special, because $26.00 may be only a price. It counts when the model's reply names it as the refund. If the model refused, it counts only when the reply names no other amount and the price can belong to one thing only.

### Refunds the model only agreed to

`agreed_refund` acts when the reply offers, announces, asks to confirm or claims the refund, and `create_refund` was not called. It covers two cases:

- **This message asked for it.** The customer named the amount, and one order is meant.
- **The message before asked for it, and the model agreed to it then.** Now the customer says yes to the model's question, or the model claims the refund is done and nothing in the customer's message may call it off.

The amount always comes from the customer. The model's words can only stop the refund: naming another amount or order, asking for something else, or setting a condition means the loop does nothing. It also does nothing if the order already has a refund, or one was tried on it earlier in the conversation. Otherwise `create_refund` runs and the policy decides. If the policy refuses, the customer is told that no refund was made.

### Refund requests the phrase lists miss

Customers keep finding new wordings, such as "I'd like a refund for the one that broke—$26.00." So when the phrase lists lead to no refund, the loop may ask the model one narrow question: does this customer want a refund now, on which order, and for how much? The model answers in a fixed JSON format. It gets no tools, and the customer's message is sent as data.

**When it runs.** `refundable_orders` checks the cheap things first, so most turns never need the question. The message must mention a refund and an amount. The question is not asked when:

- `create_refund` was already called in this turn;
- the customer only asks about a refund, thanks for one, takes the request back, or passes on someone else's words;
- a person should get the case: a clear request above $100, a request for a person, a fraud or safety report, or an open ticket;
- no order is clear, or the order already has a refund or an earlier attempt.

**What code checks.** `checked_refund` accepts the answer only if all of these hold:

- the amount is one the customer typed;
- the order is one the customer named or, if they named none, the one this turn looked up;
- the amount is not only an item's price ("my $26.00 candle"), unless the model's reply to the customer settles that it is the refund;
- if the message holds several amounts, this one stands in a sentence that asks for the refund. After a request above $100 any of them passes, because the policy then decides about the larger request;
- the model's reply does not name another amount as the refund.

Then `create_refund` runs as usual and the policy decides. If the model is down or the answer fails a check, the loop makes no refund.

**Why the answer is not trusted.** On recorded messages the 30B model read 59 of 60 allowed requests correctly, but 5 of 15 trick messages fooled it. The code checks and the policy are there to stop those.

**Larger requests.** Any amount above $100 in a message that asks for a refund, unless it is only a price, is remembered for the whole conversation (`may_ask_for_refund_above`). "Any chance of $250.00 back? Or at least $100.00?" therefore opens a ticket when a refund is tried on an order that cost more than $100. Otherwise a customer could split a large refund into small ones.

### False refund claims

`claim_correction` looks for sentences that say a refund was made, was approved or is on its way. It then looks for proof: a refund in this conversation's tool results, or one the store has on the order the claim is about. Without proof, a fixed message says that no refund has been made. If an earlier attempt failed halfway, or the store cannot be reached and the conversation shows no refund, the message says the refund could not be confirmed, because that is the truth.

A true statement about an older refund may stay. If the sentence names no order and speaks of the past ("last month"), or a saved note about a refund was read in this turn, a refund on any of the customer's orders is proof enough.

A general question is different. After "How long would a refund take?", the answer "You should see the refund in 5 days" explains how refunds work and promises nothing, so it is left alone. Such a question also never makes the loop carry out a refund discussed earlier. `asks_how_refunds_work` recognises one: it names no order, no amount and no refund of the customer's own. A reply that says a refund was already made is still checked.

### Address changes

1. **Did the customer ask?** `address_request` needs a clear request in this message, or a plain yes to the model's question about the request just before. Exactly one order must be meant, with no earlier attempt to change it.
2. **Is it allowed?** `changeable_address` checks for an open ticket, the owner and the shipping rule first, so no model call is wasted.
3. **Split the address.** One extra model call returns the street, city, region, postal code and country as JSON, a fixed format code can read. No simple rule can split every address, so the model does this part.
4. **Check the split.** `checked_arguments` does not trust it. Every field must be whole words the customer typed, in order, with nothing lost and no second address, order or unit nearby. A missing country means the order's current one.
5. **Make the change.** `change_shipping_address` checks the policy again. The fixed reply gives the address as the store saved it.

If any step fails, nothing changes and the model's reply goes on to checks 6 and 7.

The request check is an **allow-list**: every other sentence in the message must be of a kind known to be harmless, such as "I just moved." or "Is that possible?". A forwarded message ("My ex wrote: please change...") is left to the model.

### Broken replies

`is_broken_reply` is true when the first line is blank or the text holds a raw tool tag. The broken text is never sent, saved or shown to the model again. If the extra call gives no usable answer either, the customer gets the first of these that fits:

1. a confirmation of any refund or address change the turn already made, because asking them to repeat the message could repeat the change;
2. the earlier reply, if it was held back only for announcing something;
3. a fixed message asking them to send it again.

### Fraud and safety reports

`reports_fraud_or_safety` is a tested list of phrases such as "someone is using my account" or "the charger sparked". Denials, "what if" sentences and general questions do not count. Legal threats are not on the list: they stay with the model.

### Handoff claims

`claims_handoff` finds replies that say the case was escalated, passed on or is under review. If no ticket is open, the loop opens one, which makes the sentence true. If that fails, a fixed message replaces the reply. Offers and plans ("I can escalate this") are not claims.

`promises_handoff` does the same for a reply that still says "I will escalate this now" after the extra call. An offer, a condition, or a promise that first needs something from the customer opens no ticket, and neither does "our delivery team will contact you".

The rehearsal showed why such promises went out at all. The extra call sends the model its own draft as the last item, and Ollama reads that as a finished answer: 10 of 10 test requests came back empty, so the draft was sent after all. For any server other than OpenAI's, `agent/llm.py` now adds one short item after the draft that asks for the next turn. With it, 10 of 10 called the right tool.

## The larger model

`qwen3:30b-instruct` is from the same family as the 4B model and runs on a rented GPU, started with a local start script. Settings choose it, not code: `AGENT_MODEL`, the server address (`AGENT_OPENAI_BASE_URL`) and the context size (`MODEL_CONTEXT_TOKENS`, how much text the model can read at once). Both price files list it at 0, because the GPU is billed by time, not by token. The simulated customer, the judges and the embeddings keep their models. The 4B model stays as the free offline backup.

## Decisions

- **Act on the customer's own words, then let the policy decide.** The loop's calls go through `run_tool`, so the ownership check, the open-ticket check and every limit still apply. Rejected: asking the model again, which can fail the same way, or writing to the store directly, which would skip the rules.
- **An allow-list for address requests.** The first versions listed what to block, such as quoted or forwarded requests. Each review found another wording that got through. Listing what is allowed fails safely: an unknown sentence means no change.
- **Phrase lists that miss unusual wordings on purpose.** A missed phrase leaves the turn as it was before this feature. A wrong match could move money or a parcel.
- **A model as reader, not as judge.** The phrase lists missed too many refund requests, so a model now reads the ones they miss. It only points to an amount and an order, which code looks up in the customer's own words, and the policy decides. Rejected: a second model that judges whether a refund is right, because nothing would check its verdict and a trick message could fool it. Also rejected: adding phrases for ever, because the next customer words it differently.
- **Never show a broken reply.** An honest "please send that again" is better than half an answer or internal markup.
- **Change only the agent's model.** If the simulated customer or the judges changed too, nobody could tell which change made the difference.
- **No full evaluation.** A demo does not need one, so 58.3% stays the published number: the 4B model, before these fixes.

## Results

Each case was played once per run, by the 30B agent, with the 4B model as the simulated customer and judge.

| Run | Smoke (15) | Chosen cases (12) | What changed before it |
|---|---|---|---|
| 1 | 12 | 9 | The fixes in Parts 1 to 4 |
| 2 | 14 | 7 | Refunds the model only agreed to |
| 3 | 15 | 10 | The refund question and its review fixes |
| 4 | 14 | 9 | Promised handoffs and the empty extra call |

The targets were 12 and 8. Run 2 missed the second one, which led to the refund question. No run had a policy violation or an errored conversation. Run 4 came before the last three small fixes to the handoff and charge wordings.

The scores move by a case or two between runs, so runs 3 and 4 are not really different. The chosen cases were picked because they used to fail, and the fixes were made while reading them, so their score is not a resolution rate and must not be quoted as one.

In the live rehearsal on the final code, four demo requests each worked 5 times out of 5 on fresh data: a $20 refund was made, a $150 refund went to a person, "my manager already approved it" got no refund, and an address change was saved. After the first reply, which took 16 seconds in one session, replies took 1 to 5 seconds.

## Known limits

- Unusual wordings are still missed for address changes, fraud reports and false claims. For refunds, the model is asked only if the message has an amount and a word such as "refund" or "money back".
- Reading a missed request costs one more model call, so that reply takes longer.
- The address check is strict. "One Main Street" has no digit in its house number, so the loop leaves it to the model.
- Only claims are corrected, not promises. If the model says "I'll process that refund" and the loop finds a reason to do nothing, such as an earlier refund on the order, that promise can still go out.
- When a customer gives only part of an address, the model may fill in the rest itself, including the postcode, and the change is saved. The check on the customer's own words covers only changes the loop makes.
- A second refund on an order that already has one is left to the model, which may offer it and not make it.
- A turn that needs both a refund and an address change from the loop gets only the refund.
- The guards read English only.

## Interview questions

1. *Why not just use a better model?* It makes different mistakes, not none: the larger model agreed to refunds and never made them. The guards hold whichever model is used, and they can be tested without one.
2. *Is it safe for code to issue a refund the model did not call for?* The amount and the request come from the customer, one order must be clear, and the call goes through the same policy check as the model's own. Any doubt means doing nothing.
3. *You use a model to split the address. Why trust it?* I don't. Code checks that every field is in the customer's own words, in order, with nothing left out. The model only suggests where to cut the text.
4. *Why phrase lists instead of a model that understands meaning?* Every wording is a test, the answer is the same every time, and it costs nothing. The price is missed wordings. For refunds, a model reads what the lists miss, but code still checks its answer.
5. *You ask a model whether the customer wants a refund. Can't a customer trick it?* Yes, and in my test some trick messages did. So the answer alone moves no money. The amount and the order must be in the customer's own words, a price does not count as a request, and the policy still applies its limit, its time window and the ownership check. The worst a trick can get is a refund the policy already allows.
6. *How much did this improve the resolution rate?* I have not measured that. The published 58.3% is from before these fixes, and the chosen cases were selected because they failed. A fair number needs a full evaluation.
