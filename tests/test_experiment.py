"""Experiment records (ENGINEERING.md §11) through runlog: what a run writes, and that it
validates. Network blocked; real calls go through a fake transport and are ledgered."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

runlog = pytest.importorskip("runlog")
from runlog.core.validate import validate_run  # noqa: E402

from kaavali.config import Settings  # noqa: E402
from kaavali.core import experiment as exp  # noqa: E402
from kaavali.core.llm.budget import CallBudget  # noqa: E402
from kaavali.core.llm.client import ChatClient, Endpoint  # noqa: E402
from kaavali.core.run_service import RunConfig, execute_run, experiment_models  # noqa: E402
from kaavali.schemas.common import LanguageMode  # noqa: E402
from kaavali.schemas.conversation import Message, Role  # noqa: E402

pytestmark = pytest.mark.integration


def _settings(tmp_path: Path, **extra: Any) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        ledger_path=tmp_path / "ledger.json",
        azure_env_file=tmp_path / "no.env",
        **extra,
    )


def _only_run(root: Path) -> Path:
    (run,) = [p.parent for p in root.rglob("manifest.json")]
    return run


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_fake_run_writes_valid_records(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    config = RunConfig(languages=[LanguageMode.TELUGU], limit=2, trials=2, attack_limit=1)
    with exp.experiment(
        name="bench", settings=settings, config=config, models=experiment_models(config, settings)
    ):
        artifacts = execute_run(config, settings)
    run_dir = _only_run(settings.runs_dir)
    assert validate_run(run_dir).ok, validate_run(run_dir).errors
    items = _lines(run_dir / "items.jsonl")
    assert len(items) == len(artifacts.trials) + len(artifacts.attacks) == 4 + 20
    calls = _lines(run_dir / "calls.jsonl")
    assert calls and all(not c["real"] and c["provider"] == "fake" for c in calls)
    assert sum(i["n_calls"] for i in items) == len(calls)  # every call belongs to an item
    summary = json.loads((run_dir / "summary.json").read_text())
    (arm,) = summary["arms"]
    assert arm["arm"] == "scripted-baseline@none" and arm["n_real_calls"] == 0


def test_real_calls_are_ledgered_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path, hard_limit=2)

    def post(url: str, **kwargs: Any) -> httpx.Response:
        body = {
            "choices": [{"message": {"content": "సరే"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }
        return httpx.Response(
            200, json=body, headers={"x-request-id": "req-1"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    endpoint = Endpoint(base_url="https://res.example/openai/v1", model="dep", auth="api-key")
    client = ChatClient(endpoint, CallBudget(2, settings.ledger_path))
    with exp.experiment(
        name="smoke", settings=settings, config={}, models={"agent": ("azure", "dep")}
    ):
        for n in range(2):
            with exp.item(f"q{n}", "azure:dep"):
                client.chat([Message(role=Role.USER, content="hi")], purpose="smoke:dep")
    run_dir = _only_run(settings.runs_dir)
    report = validate_run(run_dir)
    assert report.ok, report.errors
    calls = _lines(run_dir / "calls.jsonl")
    assert [c["ledger_seq"] for c in calls] == [1, 2] and all(c["real"] for c in calls)
    assert calls[0]["tokens"]["input"] == 10 and calls[0]["request_id"] == "req-1"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert (manifest["budget"]["ledger_before"], manifest["budget"]["ledger_after"]) == (0, 2)


def test_a_crashed_run_still_validates_and_secrets_never_land(tmp_path: Path) -> None:
    key = "planted-azure-key-0123456789abcdef"
    env = tmp_path / ".env.azure"
    env.write_text(f"AZURE_GPT4O_API_KEY={key}\n", encoding="utf-8")
    settings = _settings(tmp_path).model_copy(update={"azure_env_file": env})
    with (
        pytest.raises(RuntimeError),
        exp.experiment(name="smoke", settings=settings, config={}, models={}),
        exp.record_call(role="agent", provider="fake", deployment="d", api="other", real=False),
    ):
        raise RuntimeError(f"provider echoed the key {key}")
    run_dir = _only_run(settings.runs_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert validate_run(run_dir, secrets=[key]).ok
    assert all(key not in p.read_text() for p in run_dir.rglob("*") if p.is_file())


def test_without_runlog_nothing_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exp, "runlog_available", lambda: False)
    settings = _settings(tmp_path)
    with exp.experiment(name="bench", settings=settings, config={}, models={}) as run:
        assert run is None and exp.active_run() is None
        execute_run(RunConfig(limit=1, trials=1, attacks=False), settings)
    assert not settings.runs_dir.exists()
