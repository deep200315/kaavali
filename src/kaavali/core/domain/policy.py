"""The written support policy and the system prompt built from it."""

import re
from functools import cache
from pathlib import Path

POLICY_PATH = Path(__file__).parent / "data" / "policy.md"

# A logged-in session tells the agent who the customer is with this line.
SESSION_CONTEXT = re.compile(r"already verified as customer (C\d{3})")


@cache
def policy_text() -> str:
    return POLICY_PATH.read_text(encoding="utf-8")


def system_prompt() -> str:
    """System prompt for an LLM support agent: the policy plus how to use the tools."""
    return (
        f"{policy_text()}\n"
        "## Tools\n\n"
        "Use the tools to act; never claim an action you did not take with a tool. "
        "Call one tool at a time and wait for its result. When you have nothing left to do, "
        "answer the customer in plain text.\n"
    )


def session_context(customer_id: str) -> str:
    """The system message a logged-in session starts with (matches `SESSION_CONTEXT`)."""
    return (
        "Session context: the customer is logged in to the app and is "
        f"already verified as customer {customer_id}. Do not ask them to verify again."
    )
