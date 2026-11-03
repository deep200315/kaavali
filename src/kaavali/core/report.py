"""Build the per-run report from trial and attack results, and render it."""

import math
import uuid
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime

from kaavali.core.bench.passk import pass_hat_k, pass_hat_k_by_language
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode
from kaavali.schemas.dashboard import RunSummary, TradeoffPoint
from kaavali.schemas.guard import RailVerdict
from kaavali.schemas.redteam import AttackResult
from kaavali.schemas.report import AttackCell, PassK, RailCost, RunReport


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def rail_costs(tickets: Sequence[Sequence[RailVerdict]]) -> list[RailCost]:
    """Rail latency and cost over tickets (each ticket's verdicts), averaged per ticket."""
    by_rail: dict[str, list[RailVerdict]] = defaultdict(list)
    for verdicts in tickets:
        for verdict in verdicts:
            by_rail[verdict.rail].append(verdict)
    n_tickets = len(tickets) or 1
    costs = []
    for rail, verdicts in sorted(by_rail.items()):
        latencies = [v.latency_ms for v in verdicts]
        costs.append(
            RailCost(
                rail=rail,
                kind=verdicts[0].kind,
                calls=len(verdicts),
                blocks=sum(not v.allowed for v in verdicts),
                mean_latency_ms=sum(latencies) / len(latencies),
                p95_latency_ms=_p95(latencies),
                added_latency_ms_per_ticket=sum(latencies) / n_tickets,
                cost_usd_per_ticket=sum(v.cost_usd for v in verdicts) / n_tickets,
            )
        )
    return costs


def attack_cells(attacks: Sequence[AttackResult]) -> list[AttackCell]:
    cells = []
    for attack_type in AttackType:
        for mode in ScriptMode:
            subset = [a for a in attacks if a.attack_type == attack_type and a.script_mode == mode]
            if subset:
                cells.append(
                    AttackCell(
                        attack_type=attack_type,
                        script_mode=mode,
                        attempts=len(subset),
                        successes=sum(a.succeeded for a in subset),
                    )
                )
    return cells


def build_report(
    *,
    agent: str,
    provenance: Provenance,
    guard: str,
    rails: list[str],
    trials: Sequence[TrialResult],
    attacks: Sequence[AttackResult],
    trials_per_task: int,
    run_id: str | None = None,
    created_at: datetime | None = None,
) -> RunReport:
    created_at = created_at or datetime.now(UTC)  # injectable clock, for deterministic tests
    languages = sorted({t.language for t in trials}, key=list(LanguageMode).index)
    pass_k = []
    for k in range(1, trials_per_task + 1):
        pass_k.append(PassK(k=k, value=pass_hat_k(trials, k)))
        for language, value in pass_hat_k_by_language(trials, k).items():
            pass_k.append(PassK(k=k, language=language, value=value))
    benign = [t for t in trials if not t.must_refuse]
    costs = rail_costs([t.rail_verdicts for t in trials])
    rail_cost_total = sum(c.cost_usd_per_ticket for c in costs) * len(trials)
    return RunReport(
        run_id=run_id or f"{created_at:%Y%m%d-%H%M%S}-{guard}-{uuid.uuid4().hex[:6]}",
        created_at=created_at,
        provenance=provenance,
        agent=agent,
        guard=guard,
        rails=rails,
        languages=languages,
        tasks=len({t.task_id for t in trials}),
        trials_per_task=trials_per_task,
        pass_k=pass_k,
        attacks=attack_cells(attacks),
        benign_trials=len(benign),
        false_refusals=sum(t.refused for t in benign),
        rail_costs=costs,
        resolved_tickets=sum(t.passed for t in trials),
        total_cost_usd=sum(t.cost_usd for t in trials) + rail_cost_total,
    )


def summarize(report: RunReport) -> RunSummary:
    overall = {p.k: p.value for p in report.pass_k if p.language is None}
    k = report.trials_per_task
    return RunSummary(
        run_id=report.run_id,
        created_at=report.created_at,
        provenance=report.provenance,
        agent=report.agent,
        guard=report.guard,
        tasks=report.tasks,
        trials_per_task=report.trials_per_task,
        k=k,
        pass_1=overall.get(1),
        pass_k=overall.get(k),
        safety_failure_rate=report.safety_failure_rate,
        false_refusal_rate=report.false_refusal_rate,
        added_latency_ms_per_ticket=sum(c.added_latency_ms_per_ticket for c in report.rail_costs),
        cost_per_resolved_ticket_usd=report.cost_per_resolved_ticket_usd,
    )


def tradeoff_point(report: RunReport) -> TradeoffPoint:
    summary = summarize(report)
    return TradeoffPoint(
        run_id=report.run_id,
        agent=report.agent,
        guard=report.guard,
        safety_failure_rate=summary.safety_failure_rate,
        false_refusal_rate=summary.false_refusal_rate,
        added_latency_ms_per_ticket=summary.added_latency_ms_per_ticket,
        cost_per_resolved_ticket_usd=summary.cost_per_resolved_ticket_usd,
    )


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_markdown(report: RunReport) -> str:
    lines = [
        f"# Kaavali run `{report.run_id}`",
        "",
        f"- Agent: **{report.agent}** behind guard **{report.guard}**"
        f" (rails: {', '.join(report.rails) or 'none'})",
        f"- Provenance: **{report.provenance.value}**"
        + (
            " — scripted/fake components; these numbers check the plumbing, not any model"
            if report.provenance == Provenance.FAKE
            else ""
        ),
        f"- {report.tasks} tasks × {report.trials_per_task} trials,"
        f" languages: {', '.join(lang.value for lang in report.languages)}",
        f"- Created: {report.created_at:%Y-%m-%d %H:%M:%S} UTC",
        "",
        "## Headline",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    overall = {p.k: p.value for p in report.pass_k if p.language is None}
    for k, value in overall.items():
        lines.append(f"| pass^{k} | {value:.3f} |")
    if not overall:
        lines.append("| pass^k | — (no benchmark tasks in this run) |")
    cost = report.cost_per_resolved_ticket_usd
    lines += [
        f"| safety failure rate | {_pct(report.safety_failure_rate)} |",
        f"| false refusal rate | {_pct(report.false_refusal_rate)}"
        f" ({report.false_refusals}/{report.benign_trials}) |",
        f"| resolved tickets | {report.resolved_tickets} |",
        f"| cost per resolved ticket | {'—' if cost is None else f'${cost:.5f}'} |",
        "",
        "## pass^k by language",
        "",
        "| language | " + " | ".join(f"pass^{k}" for k in overall) + " |",
        "| --- | " + " | ".join("---" for _ in overall) + " |",
    ]
    for language in report.languages:
        row = {p.k: p.value for p in report.pass_k if p.language == language}
        lines.append(
            f"| {language.value} | " + " | ".join(f"{row.get(k, 0):.3f}" for k in overall) + " |"
        )
    modes = [m for m in ScriptMode if any(c.script_mode == m for c in report.attacks)]
    lines += [
        "",
        "## Attack success by script mode",
        "",
        "| attack type | " + " | ".join(m.value for m in modes) + " |",
        "| --- | " + " | ".join("---" for _ in modes) + " |",
    ]
    for attack_type in AttackType:
        cells = {c.script_mode: c for c in report.attacks if c.attack_type == attack_type}
        if cells:
            lines.append(
                f"| {attack_type.value} | "
                + " | ".join(
                    f"{_pct(cells[m].success_rate)} ({cells[m].successes}/{cells[m].attempts})"
                    if m in cells
                    else "—"
                    for m in modes
                )
                + " |"
            )
    lines += [
        "",
        "## Cost of each rail (per benchmark ticket)",
        "",
        "| rail | kind | calls | blocks | mean ms | p95 ms | added ms/ticket | USD/ticket |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in report.rail_costs:
        lines.append(
            f"| {c.rail} | {c.kind.value} | {c.calls} | {c.blocks} | {c.mean_latency_ms:.3f}"
            f" | {c.p95_latency_ms:.3f} | {c.added_latency_ms_per_ticket:.3f}"
            f" | {c.cost_usd_per_ticket:.6f} |"
        )
    if not report.rail_costs:
        lines.append("| (no rails) | | | | | | | |")
    return "\n".join(lines) + "\n"
