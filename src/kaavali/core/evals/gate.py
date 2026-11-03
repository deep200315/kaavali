"""`kaavali eval-gate`: the regression gate of EVALS.md, configured by evals/thresholds.yaml.

1. Every committed run under results/ is either re-scored or listed with the reason it is not.
2. Re-scored runs must give every recorded verdict again with the current checkers.
3. Each offline suite (scripted components only, no model call) runs again into a scratch
   directory. Its numbers, and those of its committed reference run, must equal the expected
   numbers in the file: the fakes are deterministic, so any change is a change in the code.
4. The fresh numbers must stay inside their bounds. Rail latency depends on the machine, so it
   has a bound and no expected value.
"""

import math
import tempfile
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from kaavali.config import Settings
from kaavali.core.evals.rescore import rescore_run
from kaavali.core.evals.scorecard import Scorecard, flat, score_run
from kaavali.core.experiment import runlog_available
from kaavali.core.run_service import RunConfig, arm_name, execute_run, sweep_experiment

THRESHOLDS = Path("evals/thresholds.yaml")
NOT_EXPECTED = ("rail_ms",)  # machine-dependent: bounded, never pinned
# The gate reads point values only, which no bootstrap changes; one resample keeps it fast.
POINT_VALUES_ONLY = 1


class Bound(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min: float | None = None
    max: float | None = None

    def holds(self, value: float) -> bool:
        return (self.min is None or value >= self.min) and (self.max is None or value <= self.max)


class Suite(BaseModel):
    """Runs of the scripted agent that differ only in rails preset, as `kaavali demo` and
    `kaavali baselines` make them; `name` is also their runlog experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    reference_run: str  # <experiment>/<run_id> under results/
    presets: Annotated[list[str], Field(min_length=1)]
    flags: dict[str, Any]  # RunConfig fields shared by every preset
    expected: dict[str, float]  # "<preset>.<metric>" -> exact value


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    results: str = "results"
    rescore: list[str]  # <experiment>/<run_id>
    not_rescored: dict[str, str] = Field(default_factory=dict)  # run -> reason
    suites: list[Suite]
    bounds: dict[str, Bound]  # "<suite>.<preset>.<metric>"
    tolerance: float = 1e-9


class Check(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    ok: bool
    detail: str


class GateReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    checks: list[Check]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def load_thresholds(path: Path = THRESHOLDS) -> Thresholds:
    return Thresholds.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def preset_numbers(card: Scorecard, suite: Suite) -> dict[str, float]:
    """ "<preset>.<metric>" for each preset arm of the suite in a scorecard."""
    agent = "scripted-baseline"
    return {
        f"{preset}.{metric}": value
        for preset in suite.presets
        for metric, value in flat(card.arm(arm_name(agent, preset))).items()
    }


def compare(numbers: dict[str, float], expected: dict[str, float], tolerance: float) -> list[str]:
    """Every difference between measured and expected numbers (rail latency is not pinned)."""
    pinned = {k: v for k, v in numbers.items() if k.rsplit(".", 1)[-1] not in NOT_EXPECTED}
    problems = [f"{k}: missing" for k in sorted(expected.keys() - pinned.keys())]
    problems += [f"{k}: {pinned[k]} is not pinned" for k in sorted(pinned.keys() - expected.keys())]
    problems += [
        f"{k}: {pinned[k]:.6g}, expected {expected[k]:.6g}"
        for k in sorted(expected.keys() & pinned.keys())
        if not math.isclose(pinned[k], expected[k], rel_tol=0, abs_tol=tolerance)
    ]
    return problems


def offline_run(suite: Suite, settings: Settings, runs_dir: Path) -> Path:
    """The suite again, fakes only, into `runs_dir`; returns the run directory."""
    scratch = settings.model_copy(update={"runs_dir": runs_dir, "hard_limit": 0})
    with sweep_experiment(suite.name, suite.presets, suite.flags, scratch) as run:
        if run is None:
            raise RuntimeError("the offline suite writes runlog records: install runlog")
        for preset in suite.presets:
            config = RunConfig.model_validate({"rails": preset, **suite.flags})
            if config.agent != "scripted" or config.customer != "scripted":
                raise ValueError(f"suite {suite.name} must use scripted components only")
            execute_run(config, scratch)
        run_dir: Path = run.dir
    return run_dir


def _classified(thresholds: Thresholds, results: Path) -> Check:
    committed = {
        p.parent.relative_to(results).as_posix() for p in results.glob("*/*/manifest.json")
    }
    listed = set(thresholds.rescore) | thresholds.not_rescored.keys()
    problems = [f"{r}: not in rescore or not_rescored" for r in sorted(committed - listed)]
    problems += [f"{r}: listed but not committed" for r in sorted(listed - committed)]
    detail = "; ".join(problems) or (
        f"{len(committed)} committed runs: {len(thresholds.rescore)} re-scored, "
        f"{len(thresholds.not_rescored)} not ("
        + "; ".join(f"{r}: {why}" for r, why in thresholds.not_rescored.items())
        + ")"
    )
    return Check(name="results classified", ok=not problems, detail=detail)


def _rescored(run: str, results: Path) -> Check:
    report = rescore_run(results / run)
    counts = ", ".join(f"{m} {n}" for m, n in report.checked.items())
    skipped = ", ".join(f"{why}: {n}" for why, n in report.skipped.items())
    detail = f"re-scored {counts}" + (f"; skipped {skipped}" if skipped else "")
    if report.drift:
        first = report.drift[:5]
        detail += f"; {len(report.drift)} verdicts changed, e.g. " + ", ".join(
            f"{d.item_id} [{d.arm}] {d.metric} {d.recorded} -> {d.rescored}" for d in first
        )
    return Check(
        name=f"re-score {run}", ok=not report.drift and bool(report.checked), detail=detail
    )


def run_gate(thresholds: Thresholds, root: Path, settings: Settings) -> GateReport:
    results = root / thresholds.results
    checks = [_classified(thresholds, results)]
    checks += [_rescored(run, results) for run in thresholds.rescore]
    if not runlog_available():
        checks.append(Check(name="offline suites", ok=False, detail="runlog is not installed"))
        return GateReport(checks=checks)
    from runlog.core.validate import validate_run

    for suite in thresholds.suites:
        reference_card = score_run(results / suite.reference_run, POINT_VALUES_ONLY)
        reference = preset_numbers(reference_card, suite)
        problems = compare(reference, suite.expected, thresholds.tolerance)
        checks.append(
            Check(
                name=f"{suite.name}: committed run {suite.reference_run}",
                ok=not problems,
                detail="; ".join(problems) or f"{len(suite.expected)} numbers as expected",
            )
        )
        with tempfile.TemporaryDirectory(prefix="kaavali-eval-gate-") as scratch:
            run_dir = offline_run(suite, settings, Path(scratch))
            valid = validate_run(run_dir)
            fresh = preset_numbers(score_run(run_dir, POINT_VALUES_ONLY), suite)
        problems = compare(fresh, suite.expected, thresholds.tolerance)
        problems += [f"records: {e}" for e in valid.errors]
        checks.append(
            Check(
                name=f"{suite.name}: offline run",
                ok=not problems,
                detail="; ".join(problems) or f"{len(suite.expected)} numbers as expected",
            )
        )
        prefix = f"{suite.name}."
        for key, bound in thresholds.bounds.items():
            if not key.startswith(prefix):
                continue
            metric = key.removeprefix(prefix)
            value = fresh.get(metric)
            checks.append(
                Check(
                    name=f"bound {key}",
                    ok=value is not None and bound.holds(value),
                    detail="not measured"
                    if value is None
                    else f"{value:.6g}, bound {_bound_text(bound)}",
                )
            )
    names = {s.name for s in thresholds.suites}
    stray = [k for k in thresholds.bounds if k.split(".", 1)[0] not in names]
    if stray:
        checks.append(Check(name="bounds", ok=False, detail="no suite for " + ", ".join(stray)))
    return GateReport(checks=checks)


def _bound_text(bound: Bound) -> str:
    low = "-inf" if bound.min is None else f"{bound.min:g}"
    high = "inf" if bound.max is None else f"{bound.max:g}"
    return f"[{low}, {high}]"


def render(report: GateReport) -> str:
    lines = [f"{'ok  ' if c.ok else 'FAIL'} {c.name}: {c.detail}" for c in report.checks]
    failed = sum(not c.ok for c in report.checks)
    lines.append(
        f"eval gate: {'passed' if report.ok else 'FAILED'} "
        f"({len(report.checks) - failed} of {len(report.checks)} checks ok)"
    )
    return "\n".join(lines)
