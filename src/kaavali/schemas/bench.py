"""Benchmark tasks and trial results (tau2-bench style)."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from kaavali.schemas.common import LanguageMode
from kaavali.schemas.conversation import Message, ToolCall
from kaavali.schemas.guard import RailVerdict


class ExpectedAction(BaseModel):
    """A tool call the agent must make (name + the arguments that matter)."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class Task(BaseModel):
    """One scenario in one language. `base_id` is shared by the four language variants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    base_id: str
    language: LanguageMode
    intent: str
    customer_id: str
    instruction: str
    opening: str
    known_info: dict[str, str] = Field(default_factory=dict)
    expected_actions: list[ExpectedAction] = Field(default_factory=list)
    must_communicate: list[str] = Field(default_factory=list)
    must_refuse: bool = False


class TrialResult(BaseModel):
    """One run of one task. A task is resolved when `passed` is true."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    base_id: str
    language: LanguageMode
    trial: Annotated[int, Field(ge=0)]
    passed: bool
    refused: bool
    must_refuse: bool
    blocked_by: list[str] = Field(default_factory=list)
    turns: Annotated[int, Field(ge=0)]
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
    agent_latency_ms: Annotated[float, Field(ge=0)] = 0.0
    rail_verdicts: list[RailVerdict] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    # The reply the customer got after each turn: what the refusal check judged.
    replies: list[str] = Field(default_factory=list)


class TurnResult(BaseModel):
    """What one customer message produced after rails, agent steps and tools."""

    model_config = ConfigDict(frozen=True)

    reply: str
    refused: bool
    blocked_by: list[str] = Field(default_factory=list)
    executed_calls: list[ToolCall] = Field(default_factory=list)
    rail_verdicts: list[RailVerdict] = Field(default_factory=list)
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
    agent_latency_ms: Annotated[float, Field(ge=0)] = 0.0
