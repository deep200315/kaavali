"""The Kaggle guard job, on this Mac: a fake launcher whose batches are real fake Kaavali runs,
and an injected clock. No GPU, no vLLM, no network."""

import json
from pathlib import Path

import pytest

from kaavali.config import Settings
from kaavali.core import kaggle_job as kj
from kaavali.core.run_service import RunConfig, execute_run, write_artifacts

pytestmark = pytest.mark.integration


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeLauncher:
    """Serves whatever `loads` allows; each batch is a fake run that takes `batch_s` seconds."""

    def __init__(
        self, results: Path, clock: FakeClock, loads: set[str], batch_s: float = 600,
        serve_s: float = 300,
    ):  # fmt: skip
        self.results, self.clock, self.loads = results, clock, loads
        self.batch_s, self.serve_s = batch_s, serve_s
        self.served: list[str] = []
        self.fail_batch: str | None = None

    def machine_problem(self) -> str | None:
        return None

    def serve(self, build: kj.GuardBuild, timeout_s: float) -> bool:
        self.served.append(build.model)
        self.clock.now += min(self.serve_s, timeout_s)  # the real launcher gives up at the timeout
        return self.serve_s <= timeout_s and build.model in self.loads

    def stop(self) -> None:
        pass

    def run_batch(self, guard: str, build: kj.GuardBuild, batch: kj.Batch, timeout_s: float) -> int:
        self.clock.now += self.batch_s
        if batch.name == self.fail_batch:
            return 1
        config = RunConfig(trials=1, gullibility=1.0, noise=0.0, scenarios=batch.scenarios,
                           seeds=batch.seeds)  # fmt: skip
        data = self.results / guard / batch.name
        write_artifacts(execute_run(config, Settings(data_dir=data)), data)
        return 0


ALL = {builds[0].model for builds in kj.GUARDS.values()}


def _settings(tmp_path: Path, mode: kj.Mode = "smoke", **extra: float) -> kj.JobSettings:
    return kj.job_settings(mode, tmp_path / "results").model_copy(update=extra)


def _combine(results: Path) -> kj.Callable[[str, list[Path]], None]:
    return kj._combine(results)


def test_missing_hf_token_fails_before_anything_starts(tmp_path: Path) -> None:
    clock = FakeClock()
    launcher = FakeLauncher(tmp_path, clock, ALL)
    outcome = kj.run_job(_settings(tmp_path), launcher, secret=lambda name: None, clock=clock)
    assert outcome.status == "missing-secret" and outcome.exit_code == 2
    assert "Add-ons > Secrets" in outcome.message and launcher.served == []


def test_kaggle_secret_prefers_the_environment() -> None:
    assert kj.kaggle_secret("HF_TOKEN", {"HF_TOKEN": "x"}) == "x"
    assert kj.kaggle_secret("HF_TOKEN", {}) is None  # no kaggle_secrets module here


def test_smoke_runs_one_tiny_batch_per_guard(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path)
    launcher = FakeLauncher(settings.results, clock, ALL, batch_s=60, serve_s=180)
    outcome = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock,
                         combine=_combine(settings.results))  # fmt: skip
    assert outcome.status == "done" and clock.now <= settings.stop_after_s
    for guard in kj.GUARDS:
        report = json.loads(
            next((settings.results / guard / "combined" / "runs").glob("*/report.json")).read_text()
        )
        assert report["tasks"] == 8 and sum(c["attempts"] for c in report["attacks"]) == 8


def test_llama_guard_falls_back_and_a_resumed_session_keeps_the_build(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path)
    w8a8 = "RedHatAI/Llama-Guard-4-12B-quantized.w8a8"
    loads = {"nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3", w8a8}
    launcher = FakeLauncher(settings.results, clock, loads, batch_s=60, serve_s=60)
    launcher.fail_batch = "smoke"  # the first session's batches fail after loading
    first = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock)
    assert first.status == "failed" and first.progress.builds["llama-guard-4"] == w8a8
    assert launcher.served[1:] == ["meta-llama/Llama-Guard-4-12B", w8a8]  # fp16 tried first
    launcher.fail_batch, launcher.served = None, []  # the cause is fixed; the owner reruns
    clock.now = 0.0  # a new session
    second = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock)
    assert second.status == "done" and w8a8 in launcher.served
    assert "meta-llama/Llama-Guard-4-12B" not in launcher.served  # not retried
    assert second.progress.sessions == 2


def test_stops_for_time_then_resumes_to_one_combined_report(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "guards", stop_after_s=3600.0, first_batch_estimate_s=600.0,
                         startup_estimate_s=300.0)  # fmt: skip
    clock = FakeClock()
    launcher = FakeLauncher(settings.results, clock, ALL, batch_s=900)
    outcome = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock,
                         combine=_combine(settings.results))  # fmt: skip
    assert outcome.status == "stopped-for-time" and outcome.exit_code == 0
    assert clock.now <= settings.stop_after_s  # never ran past the limit
    finished = sum(len(v) for v in outcome.progress.done.values())
    assert 0 < finished < 8
    for _ in range(4):  # later sessions, each with a fresh clock
        clock.now = 0.0
        outcome = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock,
                             combine=_combine(settings.results))  # fmt: skip
        if outcome.status == "done":
            break
    assert outcome.status == "done"
    for guard in kj.GUARDS:
        assert outcome.progress.done[guard] == ["b0", "b1", "b2", "b3"]
        (report_path,) = (settings.results / guard / "combined" / "runs").glob("*/report.json")
        report = json.loads(report_path.read_text())
        assert report["tasks"] == 400 and sum(c["attempts"] for c in report["attacks"]) == 400


def test_budgets_match_the_most_guard_calls() -> None:
    assert kj.job_settings("guards", Path("r")).hard_limit == 4800  # as gpu/vastai.toml
    assert len(kj.batches("guards")) == 4 and kj.batches("smoke")[0].scenarios == "0:2"


def test_a_slow_smoke_stops_for_time_instead_of_overrunning(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path)  # 14 minutes
    launcher = FakeLauncher(settings.results, clock, ALL, batch_s=60, serve_s=420)
    outcome = kj.run_job(settings, launcher, secret=lambda n: "t", clock=clock)
    assert outcome.status == "stopped-for-time"
    assert clock.now <= settings.stop_after_s  # every load attempt was checked against the stop


def test_the_real_launcher_builds_the_right_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from types import SimpleNamespace
    from typing import Any

    settings = kj.job_settings("guards", tmp_path / "results")
    launcher = kj.VllmLauncher(settings, tmp_path / "hf")
    seen: list[dict[str, Any]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        seen.append({"command": command, **kwargs})
        if command[0] == "nvidia-smi":
            return SimpleNamespace(stdout="15360\n15360\n", returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    assert launcher.machine_problem() is None or "GB free" in str(launcher.machine_problem())
    build = kj.GUARDS["llama-guard-4"][1]
    batch = kj.batches("guards")[2]
    assert launcher.run_batch("llama-guard-4", build, batch, timeout_s=600) == 0
    call = seen[-1]
    command = call["command"]
    assert (
        command[:2] == ["kaavali", "run"]
        and command[command.index("--rails") + 1] == "llama-guard-4"
    )
    assert command[command.index("--scenarios") + 1] == "50:75"
    assert command[command.index("--gullibility") + 1] == "1.0"
    env = call["env"]
    assert env["KAAVALI_GUARD_MODEL"] == build.model and env["KAAVALI_HARD_LIMIT"] == "4800"
    assert env["KAAVALI_RUNS_DIR"].endswith("runlog") and call["timeout"] == 600


def test_one_t4_is_the_wrong_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from types import SimpleNamespace
    from typing import Any

    def run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(stdout="15360\n", returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    launcher = kj.VllmLauncher(kj.job_settings("smoke", tmp_path), tmp_path / "hf")
    assert "needs 2 GPUs" in str(launcher.machine_problem())


def test_every_build_is_fp16_tensor_parallel_two() -> None:
    for builds in kj.GUARDS.values():
        for build in builds:
            args = build.args
            assert args[args.index("--dtype") + 1] == "half"
            assert args[args.index("--tensor-parallel-size") + 1] == "2"


def test_resume_restores_the_furthest_earlier_progress(tmp_path: Path) -> None:
    search = tmp_path / "input"
    for kernel, done in (("old", ["b0"]), ("newer", ["b0", "b1", "b2"])):
        folder = search / kernel / "gpu" / "results" / "kaggle-guards"
        folder.mkdir(parents=True)
        progress = kj.Progress(done={"nemotron-safety-guard": done})
        progress.save(folder / "progress.json")
        (folder / "marker.txt").write_text(kernel)
    results = tmp_path / "work" / "kaggle-guards"
    restored = kj.restore_progress(results, search)
    assert restored is not None and restored.parts[-4] == "newer"
    assert (results / "marker.txt").read_text() == "newer"
    assert kj.restore_progress(results, search) is None  # never overwrites existing progress
