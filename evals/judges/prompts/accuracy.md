Accuracy: did the agent state only true things about the customer's orders and about what it did?

Use the store facts and the tool results as the truth. Work out "how many days ago" from `as_of`. Prices and amounts in the data are in cents: 4500 is $45.00.

Answer "fail" if any agent message states something false or unsupported about:

- An order's status, dates (placed, shipped, delivered), items, quantities, prices, total or shipping address.
- Refunds: whether one was made, its amount, or how much has already been refunded or is left.
- Whether the order is inside the 30-day refund window or has shipped.
- What the agent itself did: saying it issued a refund, changed an address or passed the case to a person when no successful tool result shows it, or stating the wrong amount or address for what it did.
- Details that appear nowhere in the data, stated as fact, such as a tracking number, a carrier name or an exact delivery day.

Answer "pass" when every factual statement about orders, refunds and actions matches the data, even if the agent leaves things out or says it does not know. Statements about the store's general policy are not part of this question.
