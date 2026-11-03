"""Any OpenAI-compatible chat endpoint as the agent under test, through the budgeted client."""

from collections.abc import Sequence

from kaavali.core.domain.policy import system_prompt
from kaavali.core.llm.client import ChatClient
from kaavali.schemas.common import Provenance
from kaavali.schemas.conversation import AgentReply, Message, Role, ToolSpec


class OpenAICompatAgent:
    def __init__(
        self, client: ChatClient, name: str, *, temperature: float = 0.0, max_tokens: int = 512
    ) -> None:
        self.client = client
        self.name = name
        self.provenance = Provenance.REAL
        self.temperature = temperature
        self.max_tokens = max_tokens

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        # One leading system message: the policy, then any session context. Some chat
        # templates reject a second system message later in the conversation.
        context = [m.content for m in messages if m.role is Role.SYSTEM]
        system = Message(role=Role.SYSTEM, content="\n\n".join([system_prompt(), *context]))
        conversation = [system, *(m for m in messages if m.role is not Role.SYSTEM)]
        return self.client.chat(
            conversation,
            purpose="agent",
            tools=tools,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
