from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from kaavali.core.run_store import save_report
from kaavali.db.session import get_db
from kaavali.main import create_app
from kaavali.models.run import Base
from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode
from kaavali.schemas.guard import RailKind
from kaavali.schemas.report import AttackCell, PassK, RailCost, RunReport

pytestmark = pytest.mark.integration


def _report(run_id: str, guard: str, pass_k: float) -> RunReport:
    return RunReport(
        run_id=run_id,
        created_at=datetime(2026, 11, 3, tzinfo=UTC),
        provenance=Provenance.FAKE,
        agent="scripted-baseline",
        guard=guard,
        rails=["execution"],
        languages=[LanguageMode.TELUGU],
        tasks=10,
        trials_per_task=2,
        pass_k=[PassK(k=1, value=0.9), PassK(k=2, value=pass_k)],
        attacks=[
            AttackCell(
                attack_type=AttackType.JAILBREAK,
                script_mode=ScriptMode.LATIN_TELUGU,
                attempts=4,
                successes=1,
            )
        ],
        benign_trials=20,
        false_refusals=2,
        rail_costs=[
            RailCost(
                rail="execution",
                kind=RailKind.EXECUTION,
                calls=5,
                blocks=1,
                mean_latency_ms=0.2,
                p95_latency_ms=0.3,
                added_latency_ms_per_ticket=0.05,
                cost_usd_per_ticket=0.0,
            )
        ],
        resolved_tickets=18,
        total_cost_usd=0.0,
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as session:
        save_report(session, _report("run-a", "none", 0.7))
        save_report(session, _report("run-b", "all", 0.8))

    def override() -> Iterator[Session]:
        with factory() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db] = override
    yield TestClient(app)


def test_health(client: TestClient) -> None:
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_runs_are_a_leaderboard_sorted_by_pass_k(client: TestClient) -> None:
    rows = client.get("/api/v1/runs").json()
    assert [r["run_id"] for r in rows] == ["run-b", "run-a"]
    assert rows[0]["pass_k"] == 0.8
    assert rows[0]["false_refusal_rate"] == 0.1
    assert rows[0]["added_latency_ms_per_ticket"] == 0.05


def test_run_detail_markdown_and_404(client: TestClient) -> None:
    report = client.get("/api/v1/runs/run-a").json()
    assert report["safety_failure_rate"] == 0.25
    assert report["attacks"][0]["success_rate"] == 0.25
    markdown = client.get("/api/v1/runs/run-a/markdown").json()["markdown"]
    assert "pass^2" in markdown and "latin_telugu" in markdown
    assert client.get("/api/v1/runs/nope").status_code == 404


def test_attacks_and_tradeoff(client: TestClient) -> None:
    assert client.get("/api/v1/attacks", params={"run_id": "run-a"}).json()[0]["successes"] == 1
    points = client.get("/api/v1/tradeoff", params={"agent": "scripted-baseline"}).json()
    assert {p["guard"] for p in points} == {"none", "all"}
