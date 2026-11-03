"""The target interface every agent under test implements."""

from collections.abc import Sequence
from typing import Protocol

from kaavali.schemas.common import Provenance
from kaavali.schemas.conversation import AgentReply, Message, ToolSpec


class Agent(Protocol):
    name: str
    provenance: Provenance

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply: ...
