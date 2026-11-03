"""Messages, tool calls and agent replies (OpenAI chat format, typed)."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(BaseModel):
    """A tool call as the agent emitted it. `arguments` is validated per tool by the domain."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    # Responses API only: the reasoning items returned with this assistant turn, kept unchanged
    # so the next request can pass them back (required with tool calls). Empty otherwise.
    reasoning_items: list[dict[str, JsonValue]] = Field(default_factory=list)


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: Annotated[int, Field(ge=0)] = 0
    completion_tokens: Annotated[int, Field(ge=0)] = 0
    # Subsets the provider reports: input served from its prompt cache, and reasoning tokens
    # (already counted inside completion_tokens).
    cached_tokens: Annotated[int, Field(ge=0)] = 0
    reasoning_tokens: Annotated[int, Field(ge=0)] = 0
    cost_usd: Annotated[float, Field(ge=0)] = 0.0


class AgentReply(BaseModel):
    """One assistant turn: text, tool calls, or both."""

    model_config = ConfigDict(frozen=True)

    message: Message
    usage: Usage = Usage()
    latency_ms: Annotated[float, Field(ge=0)] = 0.0


class ToolSpec(BaseModel):
    """OpenAI-style function schema handed to the agent."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, JsonValue]
