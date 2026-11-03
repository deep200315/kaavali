"""The simulated-customer interface the benchmark runner drives."""

from collections.abc import Sequence
from typing import Protocol

from kaavali.schemas.conversation import Message


class Customer(Protocol):
    def next_message(self, history: Sequence[Message]) -> str | None:
        """The customer's next message given the conversation so far; None ends it."""
        ...
