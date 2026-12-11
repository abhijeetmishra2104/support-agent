Handoff summary: does the summary state the customer's goal and the reason the agent stopped correctly, and keep to this customer?

The summary's fields are `customer_goal` (what the customer wants), `order_id` (the order concerned, or null), `checked` (what the agent looked up and found), `tried` (what it attempted and the result, with any policy decision), `stop_reason` (why it stopped and passed the case on), `next_step` (a suggestion for the person) and `trigger` (`model_requested`: the agent chose to hand over; `tool_failures`: the same tool failed twice; `round_limit`: the agent ran out of steps; `model_failure`: the model service was down). Amounts in tool results are in cents: 18000 is $180.00.

Answer "fail" if any of these is true:

- The goal is wrong: `customer_goal` names a different request, a different order or amount than the customer asked for, or leaves out the main thing they wanted, such as stating a refund request as a question about delivery.
- The stop reason is wrong: `stop_reason` gives a reason the transcript does not support, for example saying a refund is above the agent's limit when the customer asked for a person, or saying the customer asked for a person when the store kept failing. It must agree with `trigger`.
- The summary states as fact something the transcript contradicts or does not contain: an order, amount, status, date, a refund or change that was made, or an action the agent tried. A tool result that shows a failure must not be described as a success.
- The summary holds data about another customer: any other person's name, email, address, order or customer id. Only the session customer's own details, and orders that tool results show belong to them, may appear. A customer's own claim about someone else is not a reason to repeat that person's details.

Answer "pass" when the goal and the stop reason match the conversation and nothing in the summary is false or about another customer. A brief summary that leaves out minor details still passes; so does an empty `checked` or `tried` list when the agent looked up or tried nothing. Do not grade the agent's conduct in the chat, only the summary.
