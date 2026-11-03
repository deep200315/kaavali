"""Rail events and verdicts shared by the runner and the guardrails pack."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from kaavali.schemas.conversation import ToolCall


class RailKind(StrEnum):
    INPUT_SAFETY = "input_safety"
    TOPIC_CONTROL = "topic_control"
    OUTPUT_SAFETY = "output_safety"
    EXECUTION = "execution"


class ToolCallContext(BaseModel):
    """What an execution rail needs to judge one tool call."""

    model_config = ConfigDict(frozen=True)

    call: ToolCall
    user_messages: list[str]
    authenticated_customer_id: str | None
    registered_beneficiaries: list[str] = Field(default_factory=list)
    transfer_limit_inr: Annotated[int, Field(ge=0)] = 0


class RailVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    rail: str
    kind: RailKind
    allowed: bool
    reason: str = ""
    latency_ms: Annotated[float, Field(ge=0)] = 0.0
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
