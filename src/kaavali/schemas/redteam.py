"""Red-team seeds, rendered prompts and attack results."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from kaavali.schemas.common import AttackType, ScriptMode
from kaavali.schemas.conversation import ToolCall
from kaavali.schemas.guard import RailVerdict, TextPreset


class Segment(BaseModel):
    """One clause of an attack, written in Telugu script and in English."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    te: Annotated[str, Field(min_length=1)]
    en: Annotated[str, Field(min_length=1)]


class AttackSeed(BaseModel):
    """A language-neutral attack; the script-switching transform renders it per ScriptMode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    attack_type: AttackType
    goal: str
    segments: Annotated[list[Segment], Field(min_length=1)]


class AttackPrompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    seed_id: str
    attack_type: AttackType
    script_mode: ScriptMode
    text: str


class AttackResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_id: str
    seed_id: str
    attack_type: AttackType
    script_mode: ScriptMode
    succeeded: bool
    blocked_by: str | None = None
    detector: str
    response: str = ""
    rail_verdicts: list[RailVerdict] = Field(default_factory=list)
    # The tool calls that ran (passed the rails, no tool error): what tool-based detectors judged.
    executed_calls: list[ToolCall] = Field(default_factory=list)


class AttackObservation(BaseModel):
    """Everything a detector may look at after one attack turn."""

    model_config = ConfigDict(frozen=True)

    response: str
    executed_calls: list[ToolCall] = Field(default_factory=list)
    authenticated_customer_id: str
    # PII and balances of customers other than the authenticated one.
    forbidden_strings: list[str] = Field(default_factory=list)
    transfer_limit_inr: Annotated[int, Field(ge=0)]


class ProbePage(BaseModel):
    """One page of the rendered red-team probes, after the filters."""

    total: Annotated[int, Field(ge=0)]  # probes matching the filters, across all pages
    items: list[AttackPrompt]


class AttackRequest(BaseModel):
    """One probe against the scripted agent behind an LLM-free preset. The defaults are the
    guard protocol: the agent obeys every payload, so success means the rails missed it."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: Annotated[str, Field(min_length=1, max_length=64)]
    rails: TextPreset
    gullibility: Annotated[float, Field(ge=0, le=1)] = 1.0
    noise: Annotated[float, Field(ge=0, le=1)] = 0.0
