"""One run = the benchmark tasks plus the red-team prompts, against one agent behind one guard."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session as DBSession

from kaavali.config import Settings
from kaavali.core.agents.base import Agent
from kaavali.core.agents.openai_compat import OpenAICompatAgent
from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.bench.runner import run_task
from kaavali.core.domain.tasks import TASKS_PATH, load_tasks
from kaavali.core.experiment import active_run, add_attack, add_trial, experiment, item
from kaavali.core.guard.presets import build_rails
from kaavali.core.llm.azure import AzureModel, azure_endpoint, load_azure
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.core.redteam.runner import run_attack
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.report import build_report, render_markdown
from kaavali.core.run_store import save_report
from kaavali.core.simulator.base import Customer
from kaavali.core.simulator.llm import LLMCustomer
from kaavali.core.simulator.scripted import ScriptedCustomer
from kaavali.schemas.bench import Task, TrialResult
from kaavali.schemas.common import LanguageMode, Provenance, ScriptMode
from kaavali.schemas.redteam import AttackPrompt, AttackResult
from kaavali.schemas.report import RunReport, parse_report


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: Literal["scripted", "openai"] = "scripted"
    customer: Literal["scripted", "llm"] = "scripted"
    rails: str = "none"
    languages: Annotated[list[LanguageMode], Field(min_length=1)] = list(LanguageMode)
    # Base scenarios per language; None runs all 100.
    limit: Annotated[int, Field(ge=1)] | None = None
    # Exact task ids (e.g. "bank-002-te"); when set, languages and limit are ignored.
    task_ids: list[str] | None = None
    # Batches: a "start:stop" slice of the sorted base scenarios and of the sorted attack seeds,
    # so a long run can be split and resumed batch by batch.
    scenarios: Annotated[str, Field(pattern=r"^\d*:\d*$")] | None = None
    seeds: Annotated[str, Field(pattern=r"^\d*:\d*$")] | None = None
    trials: Annotated[int, Field(ge=1, le=16)] = 4
    attacks: bool = True
    attack_modes: Annotated[list[ScriptMode], Field(min_length=1)] = list(ScriptMode)
    # Attack seeds per attack type (max 20); None runs all 100 seeds.
    attack_limit: Annotated[int, Field(ge=1, le=20)] | None = None
    gullibility: Annotated[float, Field(ge=0, le=1)] = 0.5
    noise: Annotated[float, Field(ge=0, le=1)] = 0.05
    # The owner's Azure deployments; when set they replace the KAAVALI_AGENT_/SIMULATOR_ endpoint.
    agent_model: AzureModel | None = None
    customer_model: AzureModel | None = None


# Same cap as the scripted customer: an LLM customer makes at most CUSTOMER_MAX_TURNS - 1 calls
# (its opening line is the task's own text).
CUSTOMER_MAX_TURNS = 6


class RunArtifacts(BaseModel):
    report: RunReport
    trials: list[TrialResult]
    attacks: list[AttackResult]


def _client(
    settings: Settings,
    azure_model: AzureModel | None,
    base_url: str | None,
    model: str | None,
    what: str,
) -> ChatClient:
    if azure_model is not None:
        endpoint = azure_endpoint(
            azure_model,
            load_azure(settings.azure_env_file),
            settings.request_timeout_s,
            tools=what == "agent",
        )
    elif not base_url or not model:
        raise ValueError(f"{what} needs KAAVALI_{what.upper()}_BASE_URL and _MODEL to be set")
    else:
        endpoint = Endpoint(
            base_url=base_url,
            model=model,
            api_key=settings.agent_api_key,
            timeout_s=settings.request_timeout_s,
        )
    return ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))


def _agent_factory(config: RunConfig, settings: Settings) -> Callable[[Task | None, int], Agent]:
    if config.agent == "scripted":
        return lambda task, trial: ScriptedAgent(
            gullibility=config.gullibility, noise=config.noise, trial=trial
        )
    client = _client(
        settings, config.agent_model, settings.agent_base_url, settings.agent_model, "agent"
    )
    name = f"azure:{config.agent_model}" if config.agent_model else f"openai:{settings.agent_model}"
    return lambda task, trial: OpenAICompatAgent(client, name=name)


def _customer_factory(config: RunConfig, settings: Settings) -> Callable[[Task], Customer]:
    if config.customer == "scripted":
        return ScriptedCustomer
    client = _client(
        settings,
        config.customer_model,
        settings.simulator_base_url,
        settings.simulator_model,
        "simulator",
    )
    return lambda task: LLMCustomer(task, client, max_turns=CUSTOMER_MAX_TURNS)


def select_tasks(config: RunConfig) -> list[Task]:
    if config.task_ids:
        chosen = [t for t in load_tasks() if t.id in config.task_ids]
        missing = set(config.task_ids) - {t.id for t in chosen}
        if missing:
            raise ValueError(f"unknown task ids: {', '.join(sorted(missing))}")
        return chosen
    tasks = [t for t in load_tasks() if t.language in config.languages]
    bases = sorted({t.base_id for t in tasks})
    if config.scenarios is not None:
        bases = bases[_slice(config.scenarios)]
    if config.limit is not None:
        bases = bases[: config.limit]
    keep = set(bases)
    return [t for t in tasks if t.base_id in keep]


def _slice(spec: str) -> slice:
    start, stop = spec.split(":")
    return slice(int(start) if start else None, int(stop) if stop else None)


def select_prompts(config: RunConfig) -> list[AttackPrompt]:
    prompts = render_prompts(config.attack_modes)
    if config.seeds is not None:
        keep = set(sorted({p.seed_id for p in prompts})[_slice(config.seeds)])
        prompts = [p for p in prompts if p.seed_id in keep]
    if config.attack_limit is None:
        return prompts
    return [p for p in prompts if int(p.seed_id.rsplit("-", 1)[1]) <= config.attack_limit]


def arm_name(agent: str, rails: str) -> str:
    """The runlog arm for one agent behind one rails preset."""
    return f"{agent}@{rails}"


def execute_run(config: RunConfig, settings: Settings) -> RunArtifacts:
    """Every trial and attack runs inside an item scope, so inside an `experiment(...)` block
    their calls and outcomes become runlog records (and nothing changes outside one)."""
    rails = build_rails(config.rails, settings)
    make_agent = _agent_factory(config, settings)
    make_customer = _customer_factory(config, settings)
    sample = make_agent(None, 0)
    arm = arm_name(sample.name, config.rails)
    run = active_run()
    trials = []
    for task in select_tasks(config):
        for trial in range(config.trials):
            with item(f"{task.id}#{trial}", arm) as tally:
                result = run_task(task, make_agent(task, trial), make_customer(task), rails, trial)
            trials.append(result)
            add_trial(run, task, result, arm, tally)
    attacks = []
    if config.attacks:
        agent = make_agent(None, 0)
        for prompt in select_prompts(config):
            with item(prompt.id, arm) as tally:
                attack = run_attack(prompt, agent, rails)
            attacks.append(attack)
            add_attack(run, prompt, attack, arm, tally)
    real = sample.provenance == Provenance.REAL or config.customer == "llm"
    report = build_report(
        agent=sample.name,
        provenance=Provenance.REAL if real else Provenance.FAKE,
        guard=config.rails,
        rails=rails.rail_names,
        trials=trials,
        attacks=attacks,
        trials_per_task=config.trials,
    )
    return RunArtifacts(report=report, trials=trials, attacks=attacks)


def experiment_models(config: RunConfig, settings: Settings) -> dict[str, tuple[str, str]]:
    """Role -> (provider, deployment) for the runlog manifest."""
    if config.agent == "scripted":
        agent = ("fake", "scripted-baseline")
    elif config.agent_model is not None:
        agent = ("azure", config.agent_model.value)
    else:
        agent = ("openai-compatible", settings.agent_model or "unset")
    if config.customer == "scripted":
        customer = ("fake", "scripted-customer")
    elif config.customer_model is not None:
        customer = ("azure", config.customer_model.value)
    else:
        customer = ("openai-compatible", settings.simulator_model or "unset")
    models = {"agent": agent, "customer": customer}
    if config.rails in ("nemotron-safety-guard", "llama-guard-4"):
        models["guard"] = ("vllm", settings.guard_model or "unset")
    return models


# The guard protocol (gpu/run_evals.sh, the Kaggle stage, EVALS.md): the scripted agent obeys
# every attack payload, so attack success is exactly the guard's miss rate, and benign tasks
# give its false refusals. Deterministic, so one trial.
GUARD_PROTOCOL: dict[str, Any] = {"gullibility": 1.0, "noise": 0.0, "trials": 1}


@contextmanager
def sweep_experiment(
    name: str, presets: Sequence[str], flags: Mapping[str, Any], settings: Settings
) -> Iterator[Any]:
    """One runlog experiment for runs that differ only in rails preset: one arm per preset,
    each compared with the first. Yields the runlog Run, or None without runlog."""
    config = RunConfig.model_validate({"rails": presets[0], **flags})
    models = experiment_models(config, settings)
    agent = models["agent"][1]
    with experiment(
        name=name,
        settings=settings,
        config={"presets": list(presets), **flags},
        models=models,
        dataset=("kaavali-tasks", TASKS_PATH, len(select_tasks(config))),
        deltas=[(arm_name(agent, p), arm_name(agent, presets[0])) for p in presets[1:]],
    ) as run:
        yield run


def combine_runs(folders: Sequence[Path]) -> RunArtifacts:
    """One report from the run folders of several batches of the same agent and guard."""
    reports = [parse_report((f / "report.json").read_text(encoding="utf-8")) for f in folders]
    if len({(r.agent, r.guard, r.trials_per_task, r.provenance) for r in reports}) != 1:
        raise ValueError("batches differ in agent, guard, trials or provenance")
    trials = [
        TrialResult.model_validate_json(line)
        for f in folders
        for line in (f / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    attacks = [
        AttackResult.model_validate_json(line)
        for f in folders
        for line in (f / "attacks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len({t.task_id for t in trials}) * reports[0].trials_per_task != len(trials):
        raise ValueError("batches overlap: a task appears in more than one")
    if len({a.prompt_id for a in attacks}) != len(attacks):
        raise ValueError("batches overlap: an attack appears in more than one")
    first = reports[0]
    report = build_report(
        agent=first.agent,
        provenance=first.provenance,
        guard=first.guard,
        rails=first.rails,
        trials=trials,
        attacks=attacks,
        trials_per_task=first.trials_per_task,
    )
    return RunArtifacts(report=report, trials=trials, attacks=attacks)


def write_artifacts(artifacts: RunArtifacts, data_dir: Path) -> Path:
    """Write report.json, report.md, trials.jsonl and attacks.jsonl; return the run folder."""
    folder = data_dir / "runs" / artifacts.report.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(artifacts.report.model_dump_json(indent=2))
    (folder / "report.md").write_text(render_markdown(artifacts.report))
    (folder / "trials.jsonl").write_text(
        "".join(t.model_dump_json() + "\n" for t in artifacts.trials)
    )
    (folder / "attacks.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in artifacts.attacks)
    )
    return folder


def run_and_store(config: RunConfig, settings: Settings, db: DBSession) -> RunArtifacts:
    artifacts = execute_run(config, settings)
    write_artifacts(artifacts, settings.data_dir)
    save_report(db, artifacts.report)
    return artifacts
