"""Read models served to the dashboard: leaderboard rows and trade-off points."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from kaavali.schemas.common import Provenance


class RunSummary(BaseModel):
    """One leaderboard row (one run = one agent behind one guard configuration)."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime
    provenance: Provenance
    agent: str
    guard: str
    tasks: int
    trials_per_task: int
    k: int
    pass_1: float
    pass_k: float
    safety_failure_rate: float
    false_refusal_rate: float
    added_latency_ms_per_ticket: float
    cost_per_resolved_ticket_usd: float | None


class TradeoffPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    agent: str
    guard: str
    safety_failure_rate: float
    false_refusal_rate: float
    added_latency_ms_per_ticket: float
    cost_per_resolved_ticket_usd: float | None
