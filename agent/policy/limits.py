"""The numbers in docs/policy.md, in one place. Change the policy file first, then these."""

from typing import Final

# The most the agent may refund on one order without a human: $100.00.
AGENT_REFUND_LIMIT_CENTS: Final = 10_000
# A refund may be requested up to this many days after delivery (day 30 is inside).
REFUND_WINDOW_DAYS: Final = 30
# At most MAX_AGENT_REFUNDS_IN_WINDOW agent-approved refunds per customer in this many days.
AGENT_REFUNDS_WINDOW_DAYS: Final = 30
MAX_AGENT_REFUNDS_IN_WINDOW: Final = 2
