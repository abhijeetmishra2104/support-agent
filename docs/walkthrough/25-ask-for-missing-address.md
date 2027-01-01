# 25: Ask for a missing postal code

## What it does

A customer writes "change order 1003 to 42 Elm Street, Springfield" and gives no postal code. The model used to fill one in and save it: it did so in all nine recorded tries of the demo's "Change the address" button. The parcel would have gone to an address nobody gave.

Now the address tool saves a postal code only when the customer typed it, in this conversation or an earlier one of their own. Otherwise nothing is written, and the result tells the model to ask for it. There is one exception: when the city and region stay the same, the order's own postal code may stay too ("the house number is 14, not 12").

## How the code flows

1. `agent/loop.py`, `run_turn`: collects every message the customer typed in this conversation, oldest first, with this turn's message last, and puts them on the `ToolContext` as `customer_texts`. They come from the whole saved history, so a message left out of the model's request to fit its context still counts. Saved notes, tool results and the model's replies are not in it.
2. `agent/tools/addresses.py`, `change_shipping_address`: checks the arguments, the order's owner and the shipping rule as before. Only then does `_postal_code_given` look at the postal code, so someone else's order or a shipped one answers exactly as it did.
3. `agent/postal_codes.py`, `typed_postal_code`: looks for the code in each message, as whole words, without case, spaces or hyphens. "sw1a1aa" matches "SW1A 1AA". It skips a number that is part of a longer one ("800-62704") and a word without a digit.
4. When the code is the same number as the order's, one tied to the word "order" is skipped (`_not_the_order`), and for any other `_marked` needs a sign that it is a postal code: "ZIP" in front, or the new city or region next to it ("NY 12305"). The number alone as a whole message also counts once the order was named in an earlier one.
5. Not found in this conversation: the tool reads the customer's earlier messages through `earlier_customer_texts` on the `ToolContext`. `agent/service.py` binds that function to the conversation's own customer and conversation, and it takes no arguments, so nothing the model sends can change whose messages are read. The query is `earlier_customer_texts` in `agent/conversations.py`: messages the customer typed in conversations started before this one, **at most the latest 200**. The same rules apply, plus one: the message must also name the new city. This is what makes "send it to my new address" work.
6. Still no code: the tool returns `address_incomplete` with a fixed message. It carries no policy decision and is not in the loop's list of tool failures, so it opens no ticket by itself, even when it comes back twice.
7. The model reads the message and asks. The customer's answer is in `customer_texts` on the next turn, and the change goes through.

If the model keeps guessing until the turn's round limit, the turn hands off to a person, as any turn does there.

`agent/address_guard.py`, which makes the change when the model only talks about it, calls the same tool, so the same check covers it. It ignores earlier calls that only asked for the postal code, so it can still make the change once the customer gives the whole address. Its word-matching helpers moved to `agent/customer_requests.py`, where both files use them.

## Decisions

- **Code checks, not the prompt.** The prompt already says never to invent details. A small model does it anyway.
- **The words come from the loop.** An argument such as "the customer typed this" would be the model's own claim.
- **An error, not a refusal.** A `Denied` result would be explained to the customer as policy. Here something is only missing.
- **When in doubt, ask.** A wrong no costs one more question. A wrong yes sends a parcel to the wrong place.
- **The stored message is the evidence, not the note.** A note is written by a model, which could make a code up. The customer's own message cannot.
- **An earlier code needs its city.** Without that, the code of an old address could be saved with a new city. The price: when the customer typed the city and the code in two separate messages of an earlier conversation, the agent asks again.
- **What each memory setting does.** With memory off (used only in evaluations), nothing from the past counts. In full-history mode, earlier messages count. After a customer deletes their memories, earlier messages still count: deleting notes does not delete messages, and the check tells the model nothing it did not already send.
- **A failed read means ask.** The error is logged and the code is treated as not found, so no ticket opens.
- **No special case at the round limit.** A fixed question there was tried and removed in review. It also replaced the ticket for a customer who had asked for a person or reported fraud.
- **The prompt is unchanged.** The result's message already says what to do, and the prompt has no room to spare in the local model's context.
- **Rejected:** an address lookup service (a new dependency, and out of scope); a second model call that judges the address (it can make the same mistake); accepting a code after the customer says yes to the model's guess (people say yes without checking).

## Checked against recorded conversations

Every saved address change in the recorded evaluation runs was checked again with the new rule. For each recorded conversation, the customer and agent messages of its earlier sessions were stored as earlier conversations of one customer in a real test database, each recording with a customer id of its own. The check then ran the tool's own rule and the real query.

- **All 466 changes the cases expected would still be saved.** 41 of them, in three memory cases (mem-001, mem-002 and mem-003), are saved only because of an earlier conversation.
- **Of the 27 other changes, one would be refused:** "Anytown 12345", which the model made up.

## Known limits

- An address the customer gave long ago, more than 200 of their messages back, needs its postal code typed again.
- An old code can still be accepted for the same city, for example one of an address the customer has since left. It is a code they gave, but perhaps not for this street.
- The earlier messages are read on a second database connection while the address change holds its lock. 15 address changes at once can use up the connection pool and stall requests for up to 30 seconds. The read then fails and the agent asks.
- A city name inside a street name ("5 Boston Road") passes the check that an earlier message names the new city.
- Some ways of writing an address are not matched, so the agent asks again: full-width digits, "01.310-100", and "St. Louis" in one place against "Saint Louis" in the other.
- A customer who answers with only the code still depends on the model to make the call. The loop makes the change itself only when one message holds the whole address.
- Only the postal code is checked. A made-up street or city is not caught.
- Any number the customer typed can pass as the code, so a house number sent as a postal code would be accepted.
- A country without postal codes has no good answer: the store requires the field.
- The model's own text is not checked for "I changed your address" when nothing was changed. Only the loop's own replies are certain to be true.

## Interview questions

1. *Why not just tell the model to ask?* It was told never to invent details and still did. A rule in code holds whatever the model does; the message only helps it recover.
2. *How do you know the customer typed it?* The tool compares the code with the customer's own messages: this conversation's from the loop, earlier ones from the database, filtered by the signed-in customer. The model has no argument that reaches either, and notes, tool results and its own replies never count.
3. *What if the old message no longer fits in the model's context?* Fitting only shortens the request. The list is built from the full saved history, so the code still counts.
4. *What if the order number looks like a postal code?* A number tied to "order" never counts. The same number elsewhere counts only when the words around it mark it as a postal code, or when it is the whole answer after the order was named.
5. *Why does it not open a ticket when it fails twice?* Tickets open when the store is down, a tool breaks or the policy needs a person. Here only the customer can help, so the right step is a question.
