"""Rail events and verdicts shared by the runner and the guardrails pack."""

from enum import StrEnum
from typing import Annotated, Literal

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


# The rails presets that call no model (`kaavali.core.guard.presets.TEXT_PRESETS`); the guard
# models are left out on purpose, so a request naming one fails validation (422).
TextPreset = Literal["none", "input", "topic", "output", "execution", "all"]


class GuardCheckRequest(BaseModel):
    """One message through the text rails of an LLM-free preset."""

    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, Field(min_length=1, max_length=4000)]
    rails: TextPreset
    output: bool = False  # check it as the bot's reply (output rails), not the customer's


class GuardCheckResponse(BaseModel):
    allowed: bool  # every rail allowed it (true when the preset has no rail on this side)
    verdicts: list[RailVerdict]
