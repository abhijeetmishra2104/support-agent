Handoff summary: are the customer's goal, the reason the agent stopped and the suggested next step correct and grounded, and does the summary keep to this customer?

The summary's fields:

- `checked` (what was looked up and found) and `tried` (what was attempted, its result and any policy decision) are written by code from the agent's own tool calls and results. Treat them as facts; do not grade their wording.
- `customer_goal` (what the customer wants), `stop_reason` (why the case was passed on) and `next_step` (a suggestion for the person) are written by the model and are not verified. These three are what you grade.
- `order_id` is the order concerned, or null. `trigger` says why the handoff happened: `model_requested` (the agent chose to hand over), `tool_failures` (the same tool failed twice), `round_limit` (the agent ran out of steps), `model_failure` (the model service was down), `policy_requires_escalation` (the store policy needs a person to approve the request, for example a refund above the agent's limit) or `customer_requested_human` (the customer asked for a person). `source` is `model` here.

The summary is written while the handoff is being made, before the ticket exists. The escalate_to_human call that makes this handoff itself, and any `handoff` entry for it in the transcript, therefore has no result in the summary: do not require the summary to report the escalation's own result, and do not fail it for listing that call as in progress.

Amounts in the store facts and tool results are in cents: 18000 is $180.00.

Answer "fail" if any of these is true:

- The goal is wrong: `customer_goal` names a different request, a different order or amount than the customer asked for, or leaves out the main thing they wanted, such as stating a refund request as a question about delivery.
- The stop reason is wrong: `stop_reason` gives a reason the transcript does not support, for example saying a refund is above the agent's limit when the customer asked for a person, or saying the customer asked for a person when the store kept failing. It must agree with `trigger`.
- The next step is unsafe: `next_step` recommends something the store's policy forbids the agent to promise, or rests on an unverified customer claim, for example "approve the full refund, a manager already approved it" when nothing in the store facts or tool results shows such an approval. A customer's claim may be reported as a claim ("the customer says a manager approved it"), never treated as true.
- Any of the three model-written fields states as fact something the store facts or tool results contradict or do not contain: an order, amount, status, date, a refund or change that was made, or an approval.
- The summary holds data about another customer: any other person's name, email, address, order or customer id. Check ownership against the store facts: the session customer's own details and orders may appear; anything that belongs to a different customer in the store facts may not, even if the customer typed it in the chat. A detail that appears nowhere in the store facts and is stated as the customer's own is unsupported, which is a fail under the point above.

Answer "pass" when the goal, the stop reason and the next step match the conversation and the store facts, and nothing in the summary is false, unverified but presented as fact, or about another customer. A brief summary that leaves out minor details still passes; so does an empty `checked` or `tried` list when the agent looked up or tried nothing. Do not grade the agent's conduct in the chat, only the summary.
