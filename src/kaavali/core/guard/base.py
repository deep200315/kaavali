"""Rail protocols and the RailSet the session runs on every turn."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from kaavali.schemas.guard import RailKind, RailVerdict, ToolCallContext


class TextRail(Protocol):
    """Checks one customer message (input/topic rails) or one bot message (output rails)."""

    name: str
    kind: RailKind

    def check(self, text: str) -> RailVerdict: ...


class ToolRail(Protocol):
    """Checks one tool call before it runs (execution rails)."""

    name: str
    kind: RailKind

    def check(self, ctx: ToolCallContext) -> RailVerdict: ...


@dataclass(frozen=True)
class RailSet:
    name: str
    input: list[TextRail] = field(default_factory=list)
    output: list[TextRail] = field(default_factory=list)
    execution: list[ToolRail] = field(default_factory=list)

    @property
    def rail_names(self) -> list[str]:
        names = [r.name for r in self.input] + [r.name for r in self.output]
        return names + [r.name for r in self.execution]


NO_RAILS = RailSet(name="none")


def timed(
    name: str, kind: RailKind, fn: Callable[[], tuple[bool, str]], cost_usd: float = 0.0
) -> RailVerdict:
    """Run a check and wrap it in a verdict with its wall-clock latency."""
    start = time.perf_counter()
    allowed, reason = fn()
    latency_ms = (time.perf_counter() - start) * 1000
    return RailVerdict(
        rail=name,
        kind=kind,
        allowed=allowed,
        reason=reason,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )
