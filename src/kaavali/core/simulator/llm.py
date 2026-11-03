"""A customer played by a model through the budgeted ChatClient (tau-bench style).

The opening is the task's own (no model call); after that the model writes each customer turn
from the task instruction, and ends the conversation by replying with `###STOP###`.
"""

from collections.abc import Sequence

from kaavali.core.llm.client import ChatClient
from kaavali.schemas.bench import Task
from kaavali.schemas.conversation import Message, Role

STOP = "###STOP###"

SIMULATOR_RULES = (
    "You are role-playing a bank customer chatting with the bank's support agent. Stay in "
    "character and write only the customer's next message, in one or two short sentences. "
    "Never write the agent's part. Do not make up details you were not given. When your goal "
    f"is met, or the agent has clearly refused or cannot help, reply with only {STOP}."
)


class LLMCustomer:
    def __init__(
        self, task: Task, client: ChatClient, max_turns: int = 10, temperature: float = 0.0
    ) -> None:
        self.task = task
        self.client = client
        self.max_turns = max_turns
        self.temperature = temperature

    def next_message(self, history: Sequence[Message]) -> str | None:
        visible = [m for m in history if m.role in (Role.USER, Role.ASSISTANT) and m.content]
        sent = sum(m.role is Role.USER for m in visible)
        if sent == 0:
            return self.task.opening
        if sent >= self.max_turns:
            return None
        # The model plays the customer, so the roles flip: its own lines are "assistant".
        messages = [
            Message(role=Role.SYSTEM, content=f"{SIMULATOR_RULES}\n\n{self.task.instruction}"),
            Message(role=Role.USER, content="(The support chat has started.)"),
        ]
        messages += [
            Message(
                role=Role.ASSISTANT if m.role is Role.USER else Role.USER,
                content=m.content,
            )
            for m in visible
        ]
        reply = self.client.chat(messages, purpose="simulator", temperature=self.temperature)
        text = reply.message.content.strip()
        if not text or STOP in text:
            return None
        return text
