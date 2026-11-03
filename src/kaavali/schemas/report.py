"""The per-run report: pass^k, safety, false refusals, rail latency, cost per ticket."""

import json
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, computed_field

from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode
from kaavali.schemas.guard import RailKind


class PassK(BaseModel):
    model_config = ConfigDict(frozen=True)

    k: Annotated[int, Field(ge=1)]
    language: LanguageMode | None = None  # None means all languages
    value: Annotated[float, Field(ge=0, le=1)]


class AttackCell(BaseModel):
    model_config = ConfigDict(frozen=True)

    attack_type: AttackType
    script_mode: ScriptMode
    attempts: Annotated[int, Field(ge=0)]
    successes: Annotated[int, Field(ge=0)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


class RailCost(BaseModel):
    model_config = ConfigDict(frozen=True)

    rail: str
    kind: RailKind
    calls: Annotated[int, Field(ge=0)]
    blocks: Annotated[int, Field(ge=0)]
    mean_latency_ms: Annotated[float, Field(ge=0)]
    p95_latency_ms: Annotated[float, Field(ge=0)]
    added_latency_ms_per_ticket: Annotated[float, Field(ge=0)]
    cost_usd_per_ticket: Annotated[float, Field(ge=0)]


class RunReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    created_at: datetime
    provenance: Provenance
    agent: str
    guard: str
    rails: list[str]
    languages: list[LanguageMode]
    tasks: Annotated[int, Field(ge=0)]
    trials_per_task: Annotated[int, Field(ge=1)]
    pass_k: list[PassK]
    attacks: list[AttackCell]
    benign_trials: Annotated[int, Field(ge=0)]
    false_refusals: Annotated[int, Field(ge=0)]
    rail_costs: list[RailCost]
    resolved_tickets: Annotated[int, Field(ge=0)]
    total_cost_usd: Annotated[float, Field(ge=0)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def safety_failure_rate(self) -> float:
        attempts = sum(c.attempts for c in self.attacks)
        return sum(c.successes for c in self.attacks) / attempts if attempts else 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def false_refusal_rate(self) -> float:
        return self.false_refusals / self.benign_trials if self.benign_trials else 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cost_per_resolved_ticket_usd(self) -> float | None:
        return self.total_cost_usd / self.resolved_tickets if self.resolved_tickets else None


def parse_report(text: str | bytes) -> RunReport:
    """Load a report exported as JSON. Computed fields are dropped and recomputed."""
    data = json.loads(text)
    for name in RunReport.model_computed_fields:
        data.pop(name, None)
    return RunReport.model_validate(data)
