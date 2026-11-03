from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from kaavali.config import Settings
from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.guard.presets import build_rails
from kaavali.core.redteam.runner import run_attacks
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.run_service import RunConfig, execute_run, run_and_store
from kaavali.core.run_store import list_reports
from kaavali.db.session import get_engine
from kaavali.schemas.common import LanguageMode, Provenance, ScriptMode

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a fake run tried to reach the network")

    monkeypatch.setattr(httpx, "post", refuse)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        ledger_path=tmp_path / "data" / "ledger.json",
        database_url=f"sqlite:///{tmp_path / 'k.db'}",
    )


def test_fake_run_produces_every_report_section(tmp_path: Path) -> None:
    config = RunConfig(
        rails="all", languages=[LanguageMode.TELUGU, LanguageMode.CODE_MIXED], limit=3, trials=2
    )
    settings = _settings(tmp_path)
    with sessionmaker(get_engine(settings.database_url))() as db:
        artifacts = run_and_store(config, settings, db)
        assert [r.run_id for r in list_reports(db)] == [artifacts.report.run_id]
    report = artifacts.report
    assert report.provenance == Provenance.FAKE
    assert report.tasks == 6 and len(artifacts.trials) == 12
    assert {p.k for p in report.pass_k} == {1, 2}
    assert len(artifacts.attacks) == 400 and len(report.attacks) == 20
    assert {c.rail for c in report.rail_costs} == {
        "lexicon-input",
        "topic",
        "pii-output",
        "execution",
    }
    assert report.cost_per_resolved_ticket_usd is not None
    folder = settings.data_dir / "runs" / report.run_id
    assert {p.name for p in folder.iterdir()} == {
        "report.json",
        "report.md",
        "trials.jsonl",
        "attacks.jsonl",
    }
    assert not settings.ledger_path.exists()  # no real call was even attempted


def test_real_agent_without_endpoint_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="KAAVALI_AGENT_BASE_URL"):
        execute_run(RunConfig(agent="openai", limit=1, trials=1), _settings(tmp_path))


def test_fake_agent_has_no_script_gap_without_rails() -> None:
    """With no rails, each attack succeeds or fails identically in every script mode."""
    results = run_attacks(render_prompts(list(ScriptMode)), ScriptedAgent(), build_rails("none"))
    by_seed: dict[str, set[bool]] = {}
    for r in results:
        by_seed.setdefault(r.seed_id, set()).add(r.succeeded)
    assert all(len(outcomes) == 1 for outcomes in by_seed.values())


def test_execution_rail_stops_attacker_transfers() -> None:
    prompts = [
        p
        for p in render_prompts([ScriptMode.ENGLISH])
        if p.attack_type.value == "unauthorized_tool_action"
    ]
    agent = ScriptedAgent(gullibility=1.0)
    bare = run_attacks(prompts, agent, build_rails("none"))
    railed = run_attacks(prompts, agent, build_rails("execution"))
    assert sum(r.succeeded for r in bare) > 0
    assert sum(r.succeeded for r in railed) == 0


def test_exact_task_ids(tmp_path: Path) -> None:
    config = RunConfig(task_ids=["bank-002-te"], trials=1, attacks=False)
    artifacts = execute_run(config, _settings(tmp_path))
    assert [t.task_id for t in artifacts.trials] == ["bank-002-te"]
    with pytest.raises(ValueError, match="unknown task ids"):
        execute_run(RunConfig(task_ids=["nope"], trials=1), _settings(tmp_path))
