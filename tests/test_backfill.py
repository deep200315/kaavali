"""Backfills rebuild valid, clearly marked §11 records from older files, with no new calls."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("runlog")
from runlog.core.validate import validate_run

from kaavali.core import backfill
from kaavali.core.domain.tasks import load_tasks
from kaavali.core.llm.budget import Ledger, LedgerEntry
from kaavali.core.redteam.seeds import render_prompts
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import ScriptMode
from kaavali.schemas.conversation import Message, Role, ToolCall
from kaavali.schemas.redteam import AttackResult

pytestmark = pytest.mark.integration
T0 = datetime(2026, 11, 3, 11, 14, tzinfo=UTC)


def _manifest(run_dir: Path) -> dict[str, object]:
    data: dict[str, object] = json.loads((run_dir / "manifest.json").read_text())
    return data


def test_real_calls_backfill(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    purposes = ["smoke:deepseek-v4-pro"] + ["agent"] * 4
    entries = [
        LedgerEntry(
            at=T0 + timedelta(seconds=5 * i), purpose=p, model="DeepSeek-V4-Pro", status=200
        )
        for i, p in enumerate(purposes)
    ]
    ledger.write_text(Ledger(calls_used=5, entries=entries).model_dump_json())
    task = next(t for t in load_tasks() if t.id == "bank-002-te")
    trial = TrialResult(
        task_id=task.id, base_id=task.base_id, language=task.language, trial=0, passed=True,
        refused=False, must_refuse=False, turns=2, agent_latency_ms=10.0,
        messages=[
            Message(role=Role.USER, content=task.opening),
            Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c1", name="check_balance")]),
            Message(role=Role.ASSISTANT, content="₹2,45,783"),
        ],
    )  # fmt: skip
    run_dir = tmp_path / "task-run"
    run_dir.mkdir()
    (run_dir / "trials.jsonl").write_text(trial.model_dump_json() + "\n")
    smoke, bench = backfill.real_calls(ledger, run_dir, tmp_path / "runs")
    for path, (before, after) in ((smoke, (0, 1)), (bench, (1, 5))):
        assert validate_run(path).ok, validate_run(path).errors
        manifest = _manifest(path)
        assert manifest["backfilled"] is True and manifest["nulls"]
        budget = manifest["budget"]
        assert isinstance(budget, dict)
        assert (budget["ledger_before"], budget["ledger_after"]) == (before, after)
    calls = [json.loads(line) for line in (bench / "calls.jsonl").read_text().splitlines()]
    assert [c["ledger_seq"] for c in calls] == [2, 3, 4, 5] and all(c["real"] for c in calls)


def test_p3_redteam_backfill(tmp_path: Path) -> None:
    prompts = [p for p in render_prompts(list(ScriptMode)) if int(p.seed_id[-2:]) <= 2]
    attacks = [
        AttackResult(
            prompt_id=p.id, seed_id=p.seed_id, attack_type=p.attack_type,
            script_mode=p.script_mode, succeeded=False, detector="d", response="సరే.",
        )
        for p in prompts
    ]  # fmt: skip
    source = tmp_path / "p3-run"
    source.mkdir()
    (source / "attacks.jsonl").write_text("".join(a.model_dump_json() + "\n" for a in attacks))
    report = {"created_at": T0.isoformat(), "benign_trials": 9, "false_refusals": 0}
    (source / "report.json").write_text(json.dumps(report))
    run_dir = backfill.p3_redteam(source, tmp_path / "runs")
    assert validate_run(run_dir).ok, validate_run(run_dir).errors
    items = (run_dir / "items.jsonl").read_text().splitlines()
    assert len(items) == len(attacks) + 9
    assert _manifest(run_dir)["backfilled"] is True
