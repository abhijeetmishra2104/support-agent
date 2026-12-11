"""The simulated customer that plays each case against the agent API."""

from typing import Literal

# Why a conversation stopped: the simulated customer ended it, or it hit the turn cap.
EndReason = Literal["customer_ended", "turn_limit"]
