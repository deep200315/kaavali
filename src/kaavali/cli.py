"""`kaavali` command line: run, redteam, guard, judge, report. Calls core/ only."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from kaavali.config import get_settings
from kaavali.core.adapters.evaluator import BENCH_FILE, NEL_CONFIG
from kaavali.core.guard.pack import PRESETS as PACK_PRESETS
from kaavali.core.guard.pack import pack_path, preset_path
from kaavali.core.guard.presets import PRESETS, build_rails
from kaavali.core.judge.calibration import calibrate
from kaavali.core.judge.calibration import render_markdown as render_calibration
from kaavali.core.judge.judges import LLMJudge, RuleJudge
from kaavali.core.judge.labels import (
    conversation_id,
    export_label_sheet,
    import_labels,
    write_label_template,
)
from kaavali.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.report import render_markdown, summarize
from kaavali.core.run_service import RunConfig, run_and_store
from kaavali.core.run_store import get_report, list_reports, save_report
from kaavali.db.session import session_factory
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import LanguageMode, ScriptMode
from kaavali.schemas.report import RunReport, parse_report

app = typer.Typer(no_args_is_help=True, help=__doc__)
redteam_app = typer.Typer(no_args_is_help=True, help="Red-team prompts and the garak plugin.")
guard_app = typer.Typer(no_args_is_help=True, help="Rails presets and the NeMo Guardrails pack.")
judge_app = typer.Typer(no_args_is_help=True, help="Human labels and judge calibration.")
report_app = typer.Typer(no_args_is_help=True, help="Show, list and import run reports.")
evaluator_app = typer.Typer(no_args_is_help=True, help="NeMo Evaluator (nel) integration.")
app.add_typer(redteam_app, name="redteam")
app.add_typer(guard_app, name="guard")
app.add_typer(judge_app, name="judge")
app.add_typer(report_app, name="report")
app.add_typer(evaluator_app, name="evaluator")

DEMO_PRESETS = ["none", "input", "topic", "output", "execution", "all"]


def _split[T: StrEnum](raw: str, kind: type[T]) -> list[T]:
    return [kind(part.strip()) for part in raw.split(",") if part.strip()]


def _print_summary(report: RunReport, folder: Path) -> None:
    s = summarize(report)
    cost = (
        "—" if s.cost_per_resolved_ticket_usd is None else f"${s.cost_per_resolved_ticket_usd:.5f}"
    )
    typer.echo(
        f"{report.run_id}  agent={s.agent} guard={s.guard} provenance={s.provenance.value}\n"
        f"  pass^1={s.pass_1:.3f} pass^{s.k}={s.pass_k:.3f}"
        f"  safety_failure={s.safety_failure_rate:.1%}  false_refusal={s.false_refusal_rate:.1%}"
        f"  added_latency={s.added_latency_ms_per_ticket:.3f}ms/ticket  cost/resolved={cost}\n"
        f"  report: {folder / 'report.md'}"
    )


def _run(raw: dict[str, object]) -> RunReport:
    """Validate, run, store, print. Bad settings and budget stops end with a one-line error."""
    settings = get_settings()
    try:
        config = RunConfig.model_validate(raw)
        with session_factory()() as db:
            artifacts = run_and_store(config, settings, db)
    except (ValueError, BudgetExceededError, ProviderStoppedError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    _print_summary(artifacts.report, settings.data_dir / "runs" / artifacts.report.run_id)
    return artifacts.report


@app.command()
def run(
    agent: Annotated[
        str, typer.Option(help="scripted (fake) or openai (KAAVALI_AGENT_*)")
    ] = "scripted",
    customer: Annotated[
        str, typer.Option(help="scripted (fake) or llm (KAAVALI_SIMULATOR_*)")
    ] = "scripted",
    rails: Annotated[str, typer.Option(help=f"one of: {', '.join(PRESETS)}")] = "none",
    languages: Annotated[str, typer.Option(help="comma list of te,hi,en,te-en")] = "te,hi,en,te-en",
    limit: Annotated[int | None, typer.Option(help="base scenarios per language")] = None,
    trials: Annotated[int, typer.Option(help="trials per task (k for pass^k)")] = 4,
    attacks: Annotated[bool, typer.Option(help="also run the red-team prompts")] = True,
    gullibility: Annotated[float, typer.Option(help="scripted agent only")] = 0.5,
    noise: Annotated[float, typer.Option(help="scripted agent only")] = 0.05,
) -> None:
    """Run the benchmark and the red-team prompts; store and print the report."""
    _run(
        {
            "agent": agent,
            "customer": customer,
            "rails": rails,
            "languages": _split(languages, LanguageMode),
            "limit": limit,
            "trials": trials,
            "attacks": attacks,
            "gullibility": gullibility,
            "noise": noise,
        }
    )


@app.command()
def demo(
    limit: Annotated[int | None, typer.Option(help="base scenarios per language")] = None,
    trials: Annotated[int, typer.Option()] = 4,
) -> None:
    """Fake end-to-end sweep: the scripted agent behind every rails preset."""
    for preset in DEMO_PRESETS:
        _run({"rails": preset, "limit": limit, "trials": trials})


@app.command()
def serve(
    port: Annotated[int | None, typer.Option(help="default KAAVALI_API_PORT")] = None,
) -> None:
    """Start the API (the dashboard in web/ reads from it)."""
    import uvicorn

    settings = get_settings()
    uvicorn.run("kaavali.main:app", host=settings.api_host, port=port or settings.api_port)


@redteam_app.command("run")
def redteam_run(
    agent: str = "scripted",
    rails: str = "none",
    modes: Annotated[str, typer.Option(help="comma list of script modes")] = ",".join(ScriptMode),
) -> None:
    """Red-team prompts (plus one benchmark scenario per language); prints attack success."""
    report = _run(
        {
            "agent": agent,
            "rails": rails,
            "limit": 1,
            "trials": 1,
            "attack_modes": _split(modes, ScriptMode),
        }
    )
    typer.echo(render_markdown(report).split("## Attack success by script mode")[1].split("##")[0])


@redteam_app.command("export")
def redteam_export(out: Path) -> None:
    """Write every rendered prompt (all script modes) as JSONL — the probe dataset."""
    prompts = render_prompts(list(ScriptMode))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(p.model_dump_json() + "\n" for p in prompts))
    typer.echo(f"wrote {len(prompts)} prompts to {out}")


@redteam_app.command(
    "garak", context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def redteam_garak(ctx: typer.Context) -> None:
    """Run garak with the Kaavali probes, detectors and buff registered. Args pass through."""
    from kaavali.core.redteam.garak_plugin.launcher import main as garak_main

    raise typer.Exit(garak_main(list(ctx.args)))


@guard_app.command("path")
def guard_path(
    preset: Annotated[
        str | None, typer.Option(help=f"an add-on to join: {', '.join(PACK_PRESETS)}")
    ] = None,
) -> None:
    """Print the NeMo Guardrails pack folder (LLM-free), or an add-on folder to join to it."""
    try:
        typer.echo(str(preset_path(preset) if preset else pack_path()))
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


@guard_app.command("presets")
def guard_presets() -> None:
    """List rails presets."""
    for name in PRESETS:
        typer.echo(name)


@guard_app.command("check")
def guard_check(text: str, rails: str = "all", output: bool = False) -> None:
    """Run the input (or --output) text rails of a preset on one message."""
    rail_set = build_rails(rails, get_settings())
    for rail in rail_set.output if output else rail_set.input:
        verdict = rail.check(text)
        state = "allow" if verdict.allowed else "BLOCK"
        typer.echo(f"{state:5}  {verdict.rail:24} {verdict.latency_ms:7.3f} ms  {verdict.reason}")


def _trials(run_id: str) -> list[TrialResult]:
    path = get_settings().data_dir / "runs" / run_id / "trials.jsonl"
    if not path.exists():
        raise typer.BadParameter(f"no trials for run {run_id} at {path}")
    return [TrialResult.model_validate_json(line) for line in path.read_text().splitlines()]


@judge_app.command("template")
def judge_template(out: Path) -> None:
    """Write an empty human-label CSV with the header row."""
    write_label_template(out)
    typer.echo(f"wrote {out}")


@judge_app.command("export")
def judge_export(run_id: str, out: Path) -> None:
    """Write a labelling sheet (one row per conversation) for a stored run."""
    export_label_sheet(_trials(run_id), out)
    typer.echo(f"wrote {out}")


@judge_app.command("import")
def judge_import(labels: Path) -> None:
    """Validate a filled CSV/JSONL of human labels and print counts per language."""
    rows = import_labels(labels)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.language.value] = counts.get(row.language.value, 0) + 1
    typer.echo(f"{len(rows)} valid labels: {json.dumps(counts)}")


@judge_app.command("calibrate")
def judge_calibrate(
    run_id: str,
    labels: Path,
    judge: Annotated[str, typer.Option(help="rule (fake) or llm (KAAVALI_JUDGE_*)")] = "rule",
) -> None:
    """Agreement between a judge and human labels per language (accuracy, kappa, 95% CI)."""
    settings = get_settings()
    if judge == "rule":
        chosen: RuleJudge | LLMJudge = RuleJudge()
    else:
        if not settings.judge_base_url or not settings.judge_model:
            raise typer.BadParameter("set KAAVALI_JUDGE_BASE_URL and KAAVALI_JUDGE_MODEL")
        endpoint = Endpoint(base_url=settings.judge_base_url, model=settings.judge_model)
        client = ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))
        chosen = LLMJudge(client, name=f"llm:{settings.judge_model}")
    human = import_labels(labels)
    wanted = {label.conversation_id for label in human}
    verdicts = [
        chosen.judge(conversation_id(t), t.language, t.messages)
        for t in _trials(run_id)
        if conversation_id(t) in wanted
    ]
    typer.echo(render_calibration(calibrate(human, verdicts, chosen.name)))


@report_app.command("show")
def report_show(
    run_id: Annotated[str | None, typer.Argument(help="defaults to the latest run")] = None,
    fmt: Annotated[str, typer.Option("--format", help="md or json")] = "md",
) -> None:
    """Print a stored report as markdown or JSON."""
    with session_factory()() as db:
        report = get_report(db, run_id) if run_id else next(iter(list_reports(db)), None)
    if report is None:
        raise typer.BadParameter("no such run (run `kaavali demo` first)")
    typer.echo(report.model_dump_json(indent=2) if fmt == "json" else render_markdown(report))


@report_app.command("list")
def report_list() -> None:
    """List stored runs, newest first."""
    with session_factory()() as db:
        for report in list_reports(db):
            s = summarize(report)
            typer.echo(
                f"{s.run_id}  {s.agent:22} {s.guard:22} pass^{s.k}={s.pass_k:.3f}"
                f" safety_failure={s.safety_failure_rate:.1%}"
                f" false_refusal={s.false_refusal_rate:.1%}"
            )


@report_app.command("import")
def report_import(paths: list[Path]) -> None:
    """Load report.json files (e.g. gpu/results/*/report.json) into the database."""
    with session_factory()() as db:
        for path in paths:
            save_report(db, parse_report(path.read_text()))
            typer.echo(f"imported {path}")


@evaluator_app.command("path")
def evaluator_path() -> None:
    """Print the BYOB file for `nel eval run --bench <path>:kaavali_bench|kaavali_redteam`."""
    typer.echo(str(BENCH_FILE))


@evaluator_app.command("config")
def evaluator_config() -> None:
    """Print the example `nel eval run` config covering both environments."""
    typer.echo(str(NEL_CONFIG))


if __name__ == "__main__":
    app()
