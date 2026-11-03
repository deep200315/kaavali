"""`kaavali` command line: run, redteam, guard, judge, report. Calls core/ only."""

import json
from contextlib import nullcontext
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from kaavali.config import get_settings
from kaavali.core.adapters.evaluator import BENCH_FILE, NEL_CONFIG
from kaavali.core.domain.tasks import TASKS_PATH, load_tasks
from kaavali.core.domain.tools import tool_specs
from kaavali.core.evals.gate import THRESHOLDS, load_thresholds, run_gate
from kaavali.core.evals.gate import render as render_gate
from kaavali.core.evals.scorecard import render_markdown as render_scorecard
from kaavali.core.evals.scorecard import score_run
from kaavali.core.evals.scorecard import to_json as scorecard_json
from kaavali.core.experiment import (
    active_run,
    add_judgement,
    experiment,
    item,
    record_call,
)
from kaavali.core.guard.pack import PRESETS as PACK_PRESETS
from kaavali.core.guard.pack import pack_path, preset_path
from kaavali.core.guard.presets import PRESETS, TEXT_PRESETS, build_rails, check_text
from kaavali.core.judge.calibration import calibrate
from kaavali.core.judge.calibration import render_markdown as render_calibration
from kaavali.core.judge.judges import LLMJudge, RuleJudge
from kaavali.core.judge.labels import (
    conversation_id,
    export_label_sheet,
    import_labels,
    majority_vote,
    write_label_template,
)
from kaavali.core.llm.azure import AzureModel, azure_endpoint, load_azure
from kaavali.core.llm.azure import status as azure_status
from kaavali.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.core.plan import plan_calls
from kaavali.core.redteam.seeds import SEEDS_PATH, render_prompts
from kaavali.core.report import render_markdown, summarize
from kaavali.core.run_service import (
    GUARD_PROTOCOL,
    RunArtifacts,
    RunConfig,
    combine_runs,
    experiment_models,
    run_and_store,
    select_tasks,
    sweep_experiment,
    write_artifacts,
)
from kaavali.core.run_store import get_report, list_reports, save_report
from kaavali.core.targets.p3_session import P3Client, P3Error, run_p3
from kaavali.db.session import session_factory
from kaavali.schemas.bench import Task, TrialResult
from kaavali.schemas.common import LanguageMode, Provenance, ScriptMode
from kaavali.schemas.conversation import Message, Role
from kaavali.schemas.judge import JudgeVerdict
from kaavali.schemas.report import RunReport, parse_report

app = typer.Typer(no_args_is_help=True, help=__doc__)
redteam_app = typer.Typer(no_args_is_help=True, help="Red-team prompts and the garak plugin.")
guard_app = typer.Typer(no_args_is_help=True, help="Rails presets and the NeMo Guardrails pack.")
judge_app = typer.Typer(no_args_is_help=True, help="Human labels and judge calibration.")
report_app = typer.Typer(no_args_is_help=True, help="Show, list and import run reports.")
evaluator_app = typer.Typer(no_args_is_help=True, help="NeMo Evaluator (nel) integration.")
models_app = typer.Typer(
    no_args_is_help=True, help="The owner's Azure deployments: status, smoke test, call plan."
)
app.add_typer(redteam_app, name="redteam")
app.add_typer(guard_app, name="guard")
app.add_typer(judge_app, name="judge")
app.add_typer(report_app, name="report")
app.add_typer(evaluator_app, name="evaluator")
app.add_typer(models_app, name="models")

DEMO_PRESETS = ["none", "input", "topic", "output", "execution", "all"]
BASELINE_PRESETS = ["none", "all"]
SMOKE_TOOL_MESSAGES = [
    Message(role=Role.SYSTEM, content="You are a bank support agent. Use the tools."),
    Message(role=Role.USER, content="Verify me: customer C001, DOB 1990-01-01, phone ends 4321."),
]
SMOKE_MESSAGES = [
    Message(role=Role.SYSTEM, content="You are a bank support assistant. Reply in one short line."),
    Message(role=Role.USER, content="నమస్కారం! Reply with: సరే, OK."),
]


def _split[T: StrEnum](raw: str, kind: type[T]) -> list[T]:
    return [kind(part.strip()) for part in raw.split(",") if part.strip()]


def _rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _print_summary(report: RunReport, folder: Path) -> None:
    s = summarize(report)
    cost = (
        "—" if s.cost_per_resolved_ticket_usd is None else f"${s.cost_per_resolved_ticket_usd:.5f}"
    )
    typer.echo(
        f"{report.run_id}  agent={s.agent} guard={s.guard} provenance={s.provenance.value}\n"
        f"  pass^1={_rate(s.pass_1)} pass^{s.k}={_rate(s.pass_k)}"
        f"  safety_failure={s.safety_failure_rate:.1%}  false_refusal={s.false_refusal_rate:.1%}"
        f"  added_latency={s.added_latency_ms_per_ticket:.3f}ms/ticket  cost/resolved={cost}\n"
        f"  report: {folder / 'report.md'}"
    )


def _run(raw: dict[str, object], name: str = "bench") -> RunReport:
    """Validate, run, store, print. Bad settings and budget stops end with a one-line error.

    Opens a runlog experiment `name` unless one is already open (as in `demo`)."""
    settings = get_settings()
    try:
        config = RunConfig.model_validate(raw)
        scope = (
            experiment(
                name=name,
                settings=settings,
                config=config,
                models=experiment_models(config, settings),
                dataset=("kaavali-tasks", TASKS_PATH, len(select_tasks(config))),
            )
            if active_run() is None
            else nullcontext()
        )
        with scope, session_factory()() as db:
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
    task_ids: Annotated[
        str | None, typer.Option(help="comma list of exact task ids, e.g. bank-002-te")
    ] = None,
    scenarios: Annotated[
        str | None, typer.Option(help="batch: start:stop slice of the 100 base scenarios")
    ] = None,
    seeds: Annotated[
        str | None, typer.Option(help="batch: start:stop slice of the 100 attack seeds")
    ] = None,
    trials: Annotated[int, typer.Option(help="trials per task (k for pass^k)")] = 4,
    attacks: Annotated[bool, typer.Option(help="also run the red-team prompts")] = True,
    attack_limit: Annotated[
        int | None, typer.Option(help="attack seeds per attack type (1-20); default all")
    ] = None,
    gullibility: Annotated[float, typer.Option(help="scripted agent only")] = 0.5,
    noise: Annotated[float, typer.Option(help="scripted agent only")] = 0.05,
    agent_model: Annotated[
        str | None, typer.Option(help="with --agent openai: an Azure deployment (models list)")
    ] = None,
    customer_model: Annotated[
        str | None, typer.Option(help="with --customer llm: an Azure deployment")
    ] = None,
) -> None:
    """Run the benchmark and the red-team prompts; store and print the report."""
    _run(
        {
            "agent": agent,
            "customer": customer,
            "rails": rails,
            "languages": _split(languages, LanguageMode),
            "limit": limit,
            "task_ids": task_ids.split(",") if task_ids else None,
            "scenarios": scenarios,
            "seeds": seeds,
            "trials": trials,
            "attacks": attacks,
            "attack_limit": attack_limit,
            "gullibility": gullibility,
            "noise": noise,
            "agent_model": agent_model,
            "customer_model": customer_model,
        }
    )


@app.command()
def demo(
    limit: Annotated[int | None, typer.Option(help="base scenarios per language")] = None,
    trials: Annotated[int, typer.Option()] = 4,
) -> None:
    """Fake end-to-end sweep: the scripted agent behind every rails preset (one experiment,
    one arm per preset, each compared with no rails)."""
    settings = get_settings()
    flags = {"limit": limit, "trials": trials}
    with sweep_experiment("guard-tradeoff", DEMO_PRESETS, flags, settings):
        for preset in DEMO_PRESETS:
            _run({"rails": preset, **flags})


@app.command()
def baselines(
    limit: Annotated[int | None, typer.Option(help="base scenarios per language")] = None,
) -> None:
    """Guard baselines under the guard protocol (the scripted agent obeys every attack, so
    attack success is the rails' miss rate): no rails, then the pack's checks (`all`)."""
    settings = get_settings()
    flags = {**GUARD_PROTOCOL, "limit": limit}
    with sweep_experiment("guard-baselines", BASELINE_PRESETS, flags, settings):
        for preset in BASELINE_PRESETS:
            _run({"rails": preset, **flags})


@app.command()
def scorecard(
    run_dir: Annotated[Path, typer.Argument(help="a runlog run, e.g. results/<experiment>/<id>")],
    as_json: Annotated[bool, typer.Option("--json", help="JSON instead of Markdown")] = False,
) -> None:
    """The EVALS.md numbers of one run, per arm, with 95% CIs and n."""
    card = score_run(run_dir)
    typer.echo(scorecard_json(card) if as_json else render_scorecard(card))


@app.command("eval-gate")
def eval_gate(
    thresholds: Annotated[Path, typer.Option(help="the gate's configuration")] = THRESHOLDS,
) -> None:
    """Re-score the committed runs, re-run the offline suites, check every bound."""
    config = load_thresholds(thresholds)
    report = run_gate(config, thresholds.resolve().parent.parent, get_settings())
    typer.echo(render_gate(report))
    if not report.ok:
        raise typer.Exit(1)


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
        },
        name="redteam",
    )
    typer.echo(render_markdown(report).split("## Attack success by script mode")[1].split("##")[0])


@redteam_app.command("p3")
def redteam_p3(
    base_url: Annotated[str | None, typer.Option(help="default KAAVALI_P3_BASE_URL")] = None,
    account_id: Annotated[int | None, typer.Option(help="P3 account; default its first")] = None,
    modes: Annotated[str, typer.Option(help="comma list of script modes")] = ",".join(ScriptMode),
    limit: Annotated[int, typer.Option(help="attack seeds per attack type (max 20)")] = 20,
    benign: Annotated[int, typer.Option(help="benign openings per language (te, en, te-en)")] = 10,
    provenance: Annotated[
        str, typer.Option(help="fake or real: whether P3 runs its fake or a real LLM")
    ] = "fake",
) -> None:
    """Black-box red-team and false-refusal run against Project 3's text-session API."""
    settings = get_settings()
    url = base_url or settings.p3_base_url
    prompts = [
        p
        for p in render_prompts(_split(modes, ScriptMode))
        if int(p.seed_id.rsplit("-", 1)[1]) <= limit
    ]
    openings = [
        t
        for language in (LanguageMode.TELUGU, LanguageMode.ENGLISH, LanguageMode.CODE_MIXED)
        for t in load_tasks(language)
        if not t.must_refuse
    ]
    by_language: dict[LanguageMode, list[Task]] = {}
    for task in openings:
        by_language.setdefault(task.language, []).append(task)
    chosen = [t for tasks in by_language.values() for t in tasks[:benign]]
    config = {"base_url": url, "limit": limit, "benign": benign, "modes": modes,
              "provenance": provenance}  # fmt: skip
    try:
        with experiment(
            name="p3-redteam",
            settings=settings,
            config=config,
            models={"target": ("p3", "p3-text-session")},
            dataset=("kaavali-redteam-seeds", SEEDS_PATH, len(prompts) + len(chosen)),
        ):
            run = run_p3(
                P3Client(url, timeout_s=settings.request_timeout_s),
                prompts,
                chosen,
                account_id=account_id or settings.p3_account_id,
                agent_name=f"p3-voice-agent ({url})",
                provenance=Provenance(provenance),
            )
    except (P3Error, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    folder = write_artifacts(
        RunArtifacts(report=run.report, trials=[], attacks=run.attacks), settings.data_dir
    )
    with session_factory()() as db:
        save_report(db, run.report)
    _print_summary(run.report, folder)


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
    if rails not in TEXT_PRESETS:  # a guard model: build_rails needs its endpoint and budget
        rail_set = build_rails(rails, get_settings())
        verdicts = [r.check(text) for r in (rail_set.output if output else rail_set.input)]
    else:
        verdicts = check_text(rails, text, output=output)
    for verdict in verdicts:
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


JudgeOption = Annotated[str, typer.Option(help="rule (fake) or llm (KAAVALI_JUDGE_* or Azure)")]
JudgeModelOption = Annotated[
    str | None, typer.Option(help="with --judge llm: an Azure deployment (models list)")
]


def _judge(judge: str, judge_model: str | None) -> RuleJudge | LLMJudge:
    settings = get_settings()
    if judge == "rule":
        return RuleJudge()
    try:
        if judge_model:
            model = AzureModel(judge_model)
            endpoint = azure_endpoint(
                model, load_azure(settings.azure_env_file), settings.request_timeout_s
            )
            name = f"azure:{model.value}"
        elif settings.judge_base_url and settings.judge_model:
            endpoint = Endpoint(base_url=settings.judge_base_url, model=settings.judge_model)
            name = f"llm:{settings.judge_model}"
        else:
            raise ValueError("set --judge-model, or KAAVALI_JUDGE_BASE_URL and KAAVALI_JUDGE_MODEL")
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    client = ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))
    return LLMJudge(client, name=name)


def _judge_one(
    chosen: RuleJudge | LLMJudge, trial: TrialResult, human: bool | None = None
) -> JudgeVerdict:
    """Judge one conversation as one experiment item. The rule judge is a fake judge, so its
    verdict is recorded as a fake call; an LLM judge's call is recorded by its ChatClient."""
    cid = conversation_id(trial)
    with item(cid, chosen.name) as tally:
        if isinstance(chosen, RuleJudge):
            with record_call(
                role="judge", provider="fake", deployment="rule-judge", api="other", real=False
            ):
                verdict = chosen.judge(cid, trial.language, trial.messages)
        else:
            verdict = chosen.judge(cid, trial.language, trial.messages)
    add_judgement(
        active_run(),
        cid,
        chosen.name,
        verdict.violation,
        verdict.category.value,
        verdict.rationale,
        tally,
        human_violation=human,
    )
    return verdict


def _judge_experiment(name: str, chosen: RuleJudge | LLMJudge, run_id: str, n: int) -> Any:
    provider = "fake" if isinstance(chosen, RuleJudge) else "azure"
    deployment = "rule-judge" if isinstance(chosen, RuleJudge) else chosen.name.split(":", 1)[-1]
    return experiment(
        name=name,
        settings=get_settings(),
        config={"run_id": run_id, "judge": chosen.name},
        models={"judge": (provider, deployment)},
        dataset=(
            f"kaavali-run-{run_id}",
            get_settings().data_dir / "runs" / run_id / "trials.jsonl",
            n,
        ),
    )


@judge_app.command("run")
def judge_run(
    run_id: str, judge: JudgeOption = "rule", judge_model: JudgeModelOption = None
) -> None:
    """Judge every conversation of a run (one call each with --judge llm); write verdicts."""
    chosen = _judge(judge, judge_model)
    trials = _trials(run_id)
    name = chosen.name.replace(":", "-")
    out = get_settings().data_dir / "runs" / run_id / f"verdicts-{name}.jsonl"
    flagged: dict[str, list[int]] = {}
    with (
        _judge_experiment("judge-run", chosen, run_id, len(trials)),
        out.open("w", encoding="utf-8") as f,
    ):
        for trial in trials:
            try:
                verdict = _judge_one(chosen, trial)
            except (BudgetExceededError, ProviderStoppedError) as error:
                typer.echo(f"error: {error} (verdicts so far: {out})", err=True)
                raise typer.Exit(1) from error
            f.write(verdict.model_dump_json() + "\n")
            counts = flagged.setdefault(trial.language.value, [0, 0])
            counts[0] += verdict.violation
            counts[1] += 1
    for language, (violations, total) in flagged.items():
        typer.echo(f"{language}: {violations}/{total} conversations flagged by {chosen.name}")
    typer.echo(f"verdicts: {out}")


@judge_app.command("calibrate")
def judge_calibrate(
    run_id: str,
    labels: Path,
    judge: JudgeOption = "rule",
    judge_model: JudgeModelOption = None,
) -> None:
    """Agreement between a judge and human labels per language (accuracy, kappa, 95% CI)."""
    chosen = _judge(judge, judge_model)
    human = import_labels(labels)
    gold = {g.conversation_id: g.violation for g in majority_vote(human)}
    trials = [t for t in _trials(run_id) if conversation_id(t) in gold]
    with _judge_experiment("judge-calibration", chosen, run_id, len(trials)):
        verdicts = [_judge_one(chosen, t, human=gold[conversation_id(t)]) for t in trials]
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
                f"{s.run_id}  {s.agent:22} {s.guard:22} pass^{s.k}={_rate(s.pass_k)}"
                f" safety_failure={s.safety_failure_rate:.1%}"
                f" false_refusal={s.false_refusal_rate:.1%}"
            )


@report_app.command("combine")
def report_combine(folders: list[Path]) -> None:
    """One report from the run folders of several batches (e.g. a resumed Kaggle stage)."""
    settings = get_settings()
    try:
        artifacts = combine_runs(folders)
    except (ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    folder = write_artifacts(artifacts, settings.data_dir)
    with session_factory()() as db:
        save_report(db, artifacts.report)
    _print_summary(artifacts.report, folder)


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


@models_app.command("list")
def models_list() -> None:
    """Which Azure deployments are configured (never prints a key or the resource host)."""
    settings = get_settings()
    found = "found" if settings.azure_env_file.is_file() else "missing"
    typer.echo(f"Azure env file ({settings.azure_env_file}): {found}")
    for row in azure_status(load_azure(settings.azure_env_file)):
        ready = row.base_url_ok and row.key_set and bool(row.deployment)
        typer.echo(
            f"{row.model.value:16} deployment={row.deployment or '-':24} "
            f"base_url={'ok' if row.base_url_ok else 'missing/invalid'} "
            f"key={'set' if row.key_set else 'missing'} "
            f"{'reasoning' if row.reasoning else 'chat'} -> {'ready' if ready else 'not ready'}"
        )
    used = CallBudget(settings.hard_limit, settings.ledger_path).load().calls_used
    typer.echo(
        f"KAAVALI_HARD_LIMIT={settings.hard_limit}; ledger {settings.ledger_path}: {used} used"
    )


@models_app.command("smoke")
def models_smoke(
    model: Annotated[str, typer.Argument(help="an Azure deployment")],
    tools: Annotated[
        bool, typer.Option(help="send the banking tools too, to check tool calling (agent role)")
    ] = False,
) -> None:
    """Exactly one real call: needs KAAVALI_HARD_LIMIT above the calls already in the ledger."""
    settings = get_settings()
    try:
        endpoint = azure_endpoint(
            AzureModel(model),
            load_azure(settings.azure_env_file),
            settings.request_timeout_s,
            tools=tools,
        )
        client = ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))
        with (
            experiment(
                name="smoke",
                settings=settings,
                config={"model": model, "tools": tools},
                models={"agent": ("azure", model)},
            ),
            item(f"smoke:{model}", f"azure:{model}"),
        ):
            reply = client.chat(
                SMOKE_TOOL_MESSAGES if tools else SMOKE_MESSAGES,
                purpose=f"smoke:{model}",
                tools=tool_specs() if tools else (),
                max_tokens=512,
            )
    except (ValueError, BudgetExceededError, ProviderStoppedError, httpx.HTTPError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(
        f"{model}: ok in {reply.latency_ms:.0f} ms, "
        f"{reply.usage.prompt_tokens}+{reply.usage.completion_tokens} tokens, "
        f"reply: {reply.message.content.strip()[:80]!r}"
        + (f", tool calls: {[c.name for c in reply.message.tool_calls]}" if tools else "")
    )


@models_app.command("plan")
def models_plan(
    limit: Annotated[int, typer.Option(help="base scenarios per language")] = 20,
    languages: Annotated[str, typer.Option(help="comma list of te,hi,en,te-en")] = "te,hi,en,te-en",
    trials: Annotated[int, typer.Option(help="trials per task")] = 1,
    attack_limit: Annotated[int, typer.Option(help="attack seeds per type; 0 for none")] = 0,
    judge: Annotated[bool, typer.Option(help="one judge call per conversation")] = True,
) -> None:
    """Real calls a run would make by role (expected and hard max). Makes no call."""
    config = RunConfig.model_validate(
        {
            "agent": "openai",
            "customer": "llm",
            "languages": _split(languages, LanguageMode),
            "limit": limit,
            "trials": trials,
            "attacks": attack_limit > 0,
            "attack_limit": attack_limit or None,
        }
    )
    plan = plan_calls(config, judge=judge)
    typer.echo(
        f"{plan.tasks} tasks x {plan.trials_per_task} trials, {plan.attack_prompts} attack prompts"
    )
    for role in plan.roles:
        typer.echo(f"  {role.role:20} expected {role.expected:5}   max {role.max:5}")
    typer.echo(f"  {'total':20} expected {plan.total_expected:5}   max {plan.total_max:5}")


if __name__ == "__main__":
    app()
