"""The guard-model evals on Kaggle's free 2x T4 (GPU_PLAN.md), resumable batch by batch.

Each guard is served by vLLM in fp16 with tensor parallelism over both T4s (sm_75: no bf16, no
FP8). Llama Guard 4 12B is tried in fp16 first (24.0 GB, about 12 GB per card, tight with its
KV cache), then quantised builds. Kaavali's guard evals (the fully compliant scripted agent, so
attack success is the guard's miss rate; benign tasks give its false refusals) run in batches of
25 scenarios and 25 attack seeds. progress.json records finished batches, so a rerun resumes.
The job stops starting work before the session limit and always leaves valid partial results.

    python -m kaavali.core.kaggle_job smoke    # ~15 min: both guards load, one tiny batch each
    python -m kaavali.core.kaggle_job guards   # the full evals; rerun the same way to resume

On Kaggle (gpu/vastai.toml stages t4-*), a later session starts empty, so `--resume-from-input`
first restores the furthest earlier progress found under /kaggle/input (the earlier kernel's
output, mounted through the stage's kernel_sources).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from kaavali.core.run_service import combine_runs, write_artifacts

Mode = Literal["smoke", "guards"]
PORT = 8101
T4_ARGS = ("--dtype", "half", "--tensor-parallel-size", "2", "--max-model-len", "4096")
LLAMA_GUARD_ARGS = ("--chat-template-content-format", "openai")
HF_TOKEN_MISSING = (
    "HF_TOKEN is missing. Llama Guard 4 (meta-llama/Llama-Guard-4-12B) is gated:\n"
    "  1. accept its licence on Hugging Face with your account;\n"
    "  2. in the Kaggle notebook editor: Add-ons > Secrets > add HF_TOKEN, and attach it to this\n"
    "     notebook;\n"
    "  3. run the stage again. Nothing was downloaded or started."
)


class GuardBuild(BaseModel):
    model: str
    args: tuple[str, ...]
    note: str


GUARDS: dict[str, list[GuardBuild]] = {
    "nemotron-safety-guard": [
        GuardBuild(
            model="nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3",
            args=(*T4_ARGS, "--gpu-memory-utilization", "0.92"),
            note="fp16, 16.1 GB: about 8 GB per T4",
        )
    ],
    "llama-guard-4": [
        GuardBuild(
            model="meta-llama/Llama-Guard-4-12B",
            args=(
                *T4_ARGS,
                "--gpu-memory-utilization",
                "0.95",
                "--enforce-eager",
                *LLAMA_GUARD_ARGS,
            ),
            note="fp16, 24.0 GB: about 12 GB per T4, tight with the KV cache",
        ),
        GuardBuild(
            model="RedHatAI/Llama-Guard-4-12B-quantized.w8a8",
            args=(*T4_ARGS, "--gpu-memory-utilization", "0.92", *LLAMA_GUARD_ARGS),
            note="INT8 weights and activations, 14.9 GB; int8 kernels run on sm_75",
        ),
        GuardBuild(
            model="RedHatAI/Llama-Guard-4-12B-quantized.w4a16",
            args=(*T4_ARGS, "--gpu-memory-utilization", "0.92", *LLAMA_GUARD_ARGS),
            note="INT4 weights, 10.6 GB; its kernels may need sm_80 and fail to load",
        ),
    ],
}


class Batch(BaseModel):
    name: str
    scenarios: str
    seeds: str


def batches(mode: Mode) -> list[Batch]:
    if mode == "smoke":
        return [Batch(name="smoke", scenarios="0:2", seeds="0:2")]
    return [
        Batch(name=f"b{i}", scenarios=f"{25 * i}:{25 * (i + 1)}", seeds=f"{25 * i}:{25 * (i + 1)}")
        for i in range(4)
    ]


class JobSettings(BaseModel):
    mode: Mode
    results: Path
    # Start no new batch past this point: a 12 h session, stopping well before 11 h.
    stop_after_s: float = Field(gt=0)
    # Guard calls allowed in total for this results folder (ledger shared across sessions).
    hard_limit: int = Field(ge=0)
    first_batch_estimate_s: float = Field(gt=0)
    startup_estimate_s: float = Field(gt=0)
    min_free_disk_gb: float = 30.0


def job_settings(mode: Mode, results: Path) -> JobSettings:
    if mode == "smoke":
        # 8 tasks x 2 customer messages + 8 attacks, each checked on input and output, x 2 guards.
        # Each load gets 6 minutes (first download included): one build per guard fits in 15.
        return JobSettings(
            mode=mode,
            results=results,
            stop_after_s=15 * 60,
            hard_limit=96,
            first_batch_estimate_s=60,
            startup_estimate_s=360,
        )
    return JobSettings(
        mode=mode,
        results=results,
        stop_after_s=10.5 * 3600,
        hard_limit=4800,
        first_batch_estimate_s=1800,
        startup_estimate_s=900,
    )


class Progress(BaseModel):
    builds: dict[str, str] = Field(default_factory=dict)  # guard -> model that loaded
    done: dict[str, list[str]] = Field(default_factory=dict)  # guard -> finished batches
    failed: dict[str, str] = Field(default_factory=dict)  # this session: guard -> why
    sessions: int = 0
    batch_seconds: list[float] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)


class Outcome(BaseModel):
    status: Literal["done", "stopped-for-time", "failed", "missing-secret", "wrong-machine"]
    message: str = ""
    progress: Progress = Field(default_factory=Progress)

    @property
    def exit_code(self) -> int:
        return {"done": 0, "stopped-for-time": 0, "failed": 1}.get(self.status, 2)


class Launcher(Protocol):
    def machine_problem(self) -> str | None: ...
    def serve(self, build: GuardBuild, timeout_s: float) -> bool: ...
    def stop(self) -> None: ...
    def run_batch(self, guard: str, build: GuardBuild, batch: Batch, timeout_s: float) -> int: ...


def kaggle_secret(name: str, environ: Mapping[str, str] = os.environ) -> str | None:
    """From the environment, else from Kaggle's secret store. Never printed."""
    if environ.get(name):
        return environ[name]
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        value = UserSecretsClient().get_secret(name)
    except Exception:  # an unattached or missing secret raises
        return None
    return str(value) if value else None


def run_job(
    settings: JobSettings,
    launcher: Launcher,
    *,
    secret: Callable[[str], str | None] = kaggle_secret,
    clock: Callable[[], float] = time.monotonic,
    combine: Callable[[str, list[Path]], None] | None = None,
) -> Outcome:
    started = clock()
    token = secret("HF_TOKEN")
    if not token:
        return Outcome(status="missing-secret", message=HF_TOKEN_MISSING)
    os.environ["HF_TOKEN"] = token  # for vLLM's downloads; never logged
    if problem := launcher.machine_problem():
        return Outcome(status="wrong-machine", message=problem)
    settings.results.mkdir(parents=True, exist_ok=True)
    path = settings.results / "progress.json"
    progress = Progress.model_validate_json(path.read_text()) if path.exists() else Progress()
    progress.sessions += 1
    progress.failed = {}  # a rerun tries again: a slow first download is not a lasting failure
    progress.save(path)

    def remaining() -> float:
        return settings.stop_after_s - (clock() - started)

    def estimate() -> float:
        return max(progress.batch_seconds, default=settings.first_batch_estimate_s)

    for guard, builds in GUARDS.items():
        done = progress.done.setdefault(guard, [])
        pending = [b for b in batches(settings.mode) if b.name not in done]
        if not pending:
            continue
        chosen = [b for b in builds if b.model == progress.builds.get(guard)] or builds
        build = None
        for candidate in chosen:  # each load attempt must fit before the stop
            if remaining() < settings.startup_estimate_s + estimate():
                launcher.stop()
                return Outcome(
                    status="stopped-for-time", message="rerun to resume", progress=progress
                )
            if launcher.serve(candidate, settings.startup_estimate_s):
                build = candidate
                break
        if build is None:
            launcher.stop()
            progress.failed[guard] = "no build loaded: " + ", ".join(b.model for b in chosen)
            progress.save(path)
            continue
        progress.builds[guard] = build.model
        progress.save(path)
        try:
            for batch in pending:
                if remaining() < estimate():
                    return Outcome(
                        status="stopped-for-time", message="rerun to resume", progress=progress
                    )
                t0 = clock()
                code = launcher.run_batch(guard, build, batch, timeout_s=remaining())
                if code != 0:
                    progress.failed[guard] = f"batch {batch.name} exited {code}"
                    progress.save(path)
                    break
                progress.batch_seconds.append(clock() - t0)
                done.append(batch.name)
                progress.save(path)
        finally:
            launcher.stop()
        if len(done) == len(batches(settings.mode)) and combine is not None:
            combine(guard, sorted((settings.results / guard).glob("*/runs/*")))
    if progress.failed:
        return Outcome(status="failed", message=str(progress.failed), progress=progress)
    return Outcome(status="done", progress=progress)


class VllmLauncher:
    """Starts `vllm serve` for one guard at a time and runs `kaavali run` per batch."""

    def __init__(self, settings: JobSettings, hf_home: Path) -> None:
        self.settings = settings
        self.hf_home = hf_home
        self.process: subprocess.Popen[bytes] | None = None

    def machine_problem(self) -> str | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
        except (OSError, subprocess.CalledProcessError):
            return "nvidia-smi failed: this is not a GPU session (choose GPU T4 x2)"
        if len(out) < 2 or min(int(m) for m in out) < 15000:
            return f"needs 2 GPUs of 16 GB (GPU T4 x2); found {len(out)} with {out} MiB"
        free_gb = shutil.disk_usage(self.hf_home.parent).free / 1e9
        if free_gb < self.settings.min_free_disk_gb:
            return f"only {free_gb:.0f} GB free for model weights at {self.hf_home}"
        return None

    def serve(self, build: GuardBuild, timeout_s: float) -> bool:
        self.stop()
        logs = self.settings.results / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = (logs / f"{build.model.replace('/', '--')}.log").open("ab")
        env = {**os.environ, "HF_HOME": str(self.hf_home)}
        self.process = subprocess.Popen(
            ["vllm", "serve", build.model, "--port", str(PORT), *build.args],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                return False  # exited: out of memory, unsupported kernels, ...
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).is_success:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(10)
        return False

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def run_batch(self, guard: str, build: GuardBuild, batch: Batch, timeout_s: float) -> int:
        results = self.settings.results
        env = {
            **os.environ,
            "KAAVALI_GUARD_BASE_URL": f"http://127.0.0.1:{PORT}/v1",
            "KAAVALI_GUARD_MODEL": build.model,
            "KAAVALI_HARD_LIMIT": str(self.settings.hard_limit),
            "KAAVALI_LEDGER_PATH": str(results / "llm_ledger.json"),
            "KAAVALI_DATA_DIR": str(results / guard / batch.name),
            "KAAVALI_RUNS_DIR": str(results / "runlog"),
            "KAAVALI_DATABASE_URL": f"sqlite:///{results / 'kaavali.db'}",
        }
        command = [
            "kaavali",
            "run",
            "--agent",
            "scripted",
            "--customer",
            "scripted",
            "--gullibility",
            "1.0",
            "--noise",
            "0",
            "--trials",
            "1",
            "--attacks",
            "--rails",
            guard,
            "--scenarios",
            batch.scenarios,
            "--seeds",
            batch.seeds,
        ]
        try:
            return subprocess.run(command, env=env, timeout=max(timeout_s, 1)).returncode
        except subprocess.TimeoutExpired:
            return 124


def restore_progress(results: Path, search: Path) -> Path | None:
    """Copy the earlier results folder of the same stage (the one holding the most finished
    batches) found under `search` into `results`, unless `results` already has progress."""
    if (results / "progress.json").exists() or not search.is_dir():
        return None

    def finished(path: Path) -> int:  # unpacked archives keep no useful file times
        progress = Progress.model_validate_json(path.read_text(encoding="utf-8"))
        return sum(len(names) for names in progress.done.values())

    found = sorted(
        (p for p in search.rglob("progress.json") if p.parent.name == results.name),
        key=finished,
    )
    if not found:
        return None
    shutil.copytree(found[-1].parent, results, dirs_exist_ok=True)
    return found[-1].parent


def _combine(results: Path) -> Callable[[str, list[Path]], None]:
    def combine(guard: str, folders: list[Path]) -> None:
        write_artifacts(combine_runs(folders), results / guard / "combined")

    return combine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "guards"])
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--hf-home", type=Path, default=Path("gpu/work/hf"))
    parser.add_argument(
        "--stop-after-hours", type=float, default=None, help="stop starting work after this"
    )
    parser.add_argument("--resume-from-input", type=Path, default=None)
    args = parser.parse_args(argv)
    results = args.results or Path(f"gpu/results/kaggle-{args.mode}")
    settings = job_settings(args.mode, results)
    if args.stop_after_hours is not None:
        settings = settings.model_copy(update={"stop_after_s": args.stop_after_hours * 3600})
    if args.resume_from_input is not None:
        restored = restore_progress(results, args.resume_from_input)
        print(f"resumed from {restored}" if restored else "nothing to resume", file=sys.stderr)
    outcome = run_job(settings, VllmLauncher(settings, args.hf_home), combine=_combine(results))
    print(f"{outcome.status}: {outcome.message}".rstrip(": "), file=sys.stderr)
    print(outcome.progress.model_dump_json(indent=2))
    return outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
