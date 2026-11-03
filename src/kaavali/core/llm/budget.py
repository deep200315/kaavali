"""HARD_LIMIT enforcement with a ledger file that survives restarts."""

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

STOP_STATUSES = frozenset({401, 403, 429})


class BudgetExceededError(RuntimeError):
    pass


class ProviderStoppedError(RuntimeError):
    pass


class LedgerEntry(BaseModel):
    at: datetime
    purpose: str
    model: str
    status: int | None = None


class Ledger(BaseModel):
    calls_used: int = 0
    stopped_reason: str | None = None
    entries: list[LedgerEntry] = Field(default_factory=list)


class CallBudget:
    """Counts a call before it is sent, so a crash can never under-count."""

    def __init__(self, hard_limit: int, path: Path) -> None:
        self.hard_limit = hard_limit
        self.path = path

    def load(self) -> Ledger:
        if not self.path.exists():
            return Ledger()
        return Ledger.model_validate(json.loads(self.path.read_text()))

    def _save(self, ledger: Ledger) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(ledger.model_dump_json(indent=2))

    def reserve(self, purpose: str, model: str) -> int:
        """Take one call from the budget. Returns the entry index to record the status on."""
        ledger = self.load()
        if ledger.stopped_reason:
            raise ProviderStoppedError(
                f"stopped earlier ({ledger.stopped_reason}); calls used: {ledger.calls_used}"
            )
        if ledger.calls_used >= self.hard_limit:
            raise BudgetExceededError(
                f"HARD_LIMIT reached: {ledger.calls_used}/{self.hard_limit} real calls used. "
                "Set KAAVALI_HARD_LIMIT only after the call count is agreed."
            )
        ledger.calls_used += 1
        ledger.entries.append(LedgerEntry(at=datetime.now(UTC), purpose=purpose, model=model))
        self._save(ledger)
        return len(ledger.entries) - 1

    def record_status(self, index: int, status: int) -> None:
        ledger = self.load()
        ledger.entries[index].status = status
        if status in STOP_STATUSES:
            ledger.stopped_reason = f"HTTP {status}"
        self._save(ledger)
        if status in STOP_STATUSES:
            raise ProviderStoppedError(
                f"provider returned HTTP {status}; stopping. calls used: {ledger.calls_used}"
            )
