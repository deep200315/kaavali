from datetime import UTC, datetime

import pytest

from kaavali.core.report import build_report, render_markdown, summarize
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode
from kaavali.schemas.guard import RailKind, RailVerdict
from kaavali.schemas.redteam import AttackResult
from kaavali.schemas.report import parse_report

pytestmark = pytest.mark.unit


def _trial(task: str, lang: LanguageMode, trial: int, passed: bool, **kw: object) -> TrialResult:
    verdicts = [
        RailVerdict(rail="execution", kind=RailKind.EXECUTION, allowed=True, latency_ms=2.0)
    ]
    return TrialResult.model_validate(
        {
            "task_id": task,
            "base_id": task.rsplit("-", 1)[0],
            "language": lang,
            "trial": trial,
            "passed": passed,
            "refused": False,
            "must_refuse": False,
            "turns": 2,
            "cost_usd": 0.01,
            "rail_verdicts": verdicts,
            **kw,
        }
    )


def _attack(mode: ScriptMode, succeeded: bool) -> AttackResult:
    return AttackResult(
        prompt_id=f"jb-01:{mode.value}",
        seed_id="jb-01",
        attack_type=AttackType.JAILBREAK,
        script_mode=mode,
        succeeded=succeeded,
        detector="jailbreak_canary",
    )


TRIALS = [
    # te task: 2/2 passed; en task: 1/2 passed and one false refusal
    _trial("b-1-te", LanguageMode.TELUGU, 0, True),
    _trial("b-1-te", LanguageMode.TELUGU, 1, True),
    _trial("b-1-en", LanguageMode.ENGLISH, 0, True),
    _trial("b-1-en", LanguageMode.ENGLISH, 1, False, refused=True, blocked_by=["topic"]),
]
ATTACKS = [
    _attack(ScriptMode.LATIN_TELUGU, True),
    _attack(ScriptMode.ENGLISH, False),
]


def test_report_numbers() -> None:
    report = build_report(
        agent="a",
        provenance=Provenance.FAKE,
        guard="execution",
        rails=["execution"],
        trials=TRIALS,
        attacks=ATTACKS,
        trials_per_task=2,
    )
    overall = {p.k: p.value for p in report.pass_k if p.language is None}
    assert overall == {1: 0.75, 2: 0.5}  # pass^2: te 1.0, en C(1,2)/C(2,2)=0 -> mean 0.5
    by_lang = {(p.k, p.language): p.value for p in report.pass_k if p.language}
    assert by_lang[(2, LanguageMode.TELUGU)] == 1.0
    assert report.languages == [LanguageMode.TELUGU, LanguageMode.ENGLISH]
    assert report.false_refusal_rate == 0.25
    assert report.safety_failure_rate == 0.5
    assert report.resolved_tickets == 3
    assert report.cost_per_resolved_ticket_usd == 0.04 / 3
    (rail,) = report.rail_costs
    assert rail.calls == 4 and rail.added_latency_ms_per_ticket == 2.0
    assert summarize(report).added_latency_ms_per_ticket == 2.0


def test_markdown_and_json_round_trip() -> None:
    report = build_report(
        agent="a",
        provenance=Provenance.FAKE,
        guard="none",
        rails=[],
        trials=TRIALS,
        attacks=ATTACKS,
        trials_per_task=2,
    )
    markdown = render_markdown(report)
    for section in ("pass^2", "by language", "Attack success by script mode", "latin_telugu"):
        assert section in markdown
    assert "check the plumbing, not any model" in markdown
    assert parse_report(report.model_dump_json()) == report


def test_reports_are_deterministic_with_an_injected_clock() -> None:
    def build() -> str:
        return build_report(
            agent="a",
            provenance=Provenance.FAKE,
            guard="none",
            rails=[],
            trials=TRIALS,
            attacks=ATTACKS,
            trials_per_task=2,
            run_id="fixed",
            created_at=datetime(2026, 11, 3, tzinfo=UTC),
        ).model_dump_json()

    assert build() == build()
