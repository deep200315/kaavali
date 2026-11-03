"""Experiment records (ENGINEERING.md §11) through the shared `runlog` library.

runlog is optional (`pip install "kaavali[runlog]"`): without it every function here is a no-op
and runs work exactly as before, with no records. With it, an `experiment(...)` block writes
runs/<experiment>/<run_id>/ and every model call inside it is recorded:
- real calls by ChatClient (`record_call`), with their ledger sequence, HTTP status and tokens;
- fake agent calls by the Session, as `real=False`;
and the caller adds one item per scored trial, attack or judged conversation.
"""

import hashlib
import json
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from kaavali.config import Settings
from kaavali.core.llm.budget import CallBudget
from kaavali.schemas.bench import Task, TrialResult
from kaavali.schemas.conversation import Role, Usage
from kaavali.schemas.guard import RailVerdict
from kaavali.schemas.redteam import AttackPrompt, AttackResult

PROJECT = "04-kaavali"
log = logging.getLogger(__name__)


class CallHandle(Protocol):
    def set_http_status(self, code: int) -> None: ...
    def set_usage(self, usage: Usage) -> None: ...
    def set_request_id(self, request_id: str) -> None: ...


class _NoCall:
    def set_http_status(self, code: int) -> None:
        pass

    def set_usage(self, usage: Usage) -> None:
        pass

    def set_request_id(self, request_id: str) -> None:
        pass


@dataclass
class _ItemTally:
    calls: int = 0
    usage: list[Usage] = field(default_factory=list)


@dataclass
class _Active:
    run: Any  # runlog.Run
    item_id: str | None = None
    arm: str | None = None
    tally: _ItemTally = field(default_factory=_ItemTally)


_current: ContextVar[_Active | None] = ContextVar("kaavali_experiment", default=None)


def runlog_available() -> bool:
    try:
        import runlog  # noqa: F401
    except ImportError:
        return False
    return True


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _secrets(settings: Settings) -> list[str]:
    """The owner's Azure keys and endpoints, in memory only, for runlog to redact."""
    from kaavali.core.llm.azure import load_azure

    azure = load_azure(settings.azure_env_file)
    values: list[str] = []
    for name, value in azure:
        if name.endswith(("api_key", "base_url")) and value is not None:
            values.append(value.get_secret_value() if hasattr(value, "get_secret_value") else value)
    return [v for v in values if v]


@contextmanager
def experiment(
    *,
    name: str,
    settings: Settings,
    config: BaseModel | dict[str, Any],
    models: dict[str, tuple[str, str]],
    dataset: tuple[str, Path, int] | None = None,
    deltas: Sequence[tuple[str, str]] = (),
    clock: Any = None,
    run_id: str | None = None,
) -> Iterator[Any]:
    """Open a runlog run; yields the runlog Run, or None when runlog is not installed.

    `models` maps role -> (provider, deployment); `dataset` is (name, file, item count).
    """
    if not runlog_available():
        log.warning("runlog is not installed: no experiment records for %s", name)
        yield None
        return
    from runlog import Budget, DatasetInfo, ModelRef, Price, PriceTable, start_run

    from kaavali import __version__

    ledger = CallBudget(settings.hard_limit, settings.ledger_path)
    fake = sorted({dep for provider, dep in models.values() if provider == "fake"})
    with start_run(
        root=settings.runs_dir,
        project=PROJECT,
        experiment=name,
        config=config,
        command=sys.argv,
        seed=0,
        dataset=None
        if dataset is None
        else DatasetInfo(
            name=dataset[0],
            version=__version__,
            sha256=_sha256(dataset[1]),
            item_count=dataset[2],
        ),
        models={role: ModelRef(provider=p, deployment=d) for role, (p, d) in models.items()},
        prices=PriceTable(
            source="scripted components cost nothing; real deployments are unpriced",
            date=date.today().isoformat(),
            prices={d: Price(input_per_mtok=0.0, output_per_mtok=0.0) for d in fake},
        )
        if fake
        else None,
        budget=Budget(
            hard_limit=settings.hard_limit,
            ledger_path=str(settings.ledger_path),
            ledger_before=ledger.load().calls_used,
        ),
        ledger_after=lambda: ledger.load().calls_used,
        secrets=_secrets(settings),
        deltas=deltas,
        clock=clock,
        run_id=run_id,
    ) as run:
        token = _current.set(_Active(run=run))
        try:
            yield run
        finally:
            _current.reset(token)


@contextmanager
def item(item_id: str, arm: str) -> Iterator[_ItemTally]:
    """Calls made inside this block belong to one item of one arm."""
    active = _current.get()
    if active is None:
        yield _ItemTally()
        return
    scoped = _Active(run=active.run, item_id=item_id, arm=arm)
    token = _current.set(scoped)
    try:
        yield scoped.tally
    finally:
        _current.reset(token)


class _RunlogCall:
    def __init__(self, handle: Any, tally: _ItemTally) -> None:
        self._handle = handle
        self._tally = tally

    def set_http_status(self, code: int) -> None:
        self._handle.set_http_status(code)

    def set_usage(self, usage: Usage) -> None:
        from runlog import Tokens

        self._tally.usage.append(usage)
        self._handle.set_usage(
            Tokens(
                input=usage.prompt_tokens,
                cached_input=min(usage.cached_tokens, usage.prompt_tokens),
                output=usage.completion_tokens,
                reasoning=min(usage.reasoning_tokens, usage.completion_tokens),
            )
        )

    def set_request_id(self, request_id: str) -> None:
        self._handle.set_request_id(request_id)


@contextmanager
def record_call(
    *,
    role: str,
    provider: str,
    deployment: str,
    api: str,
    real: bool,
    ledger_seq: int | None = None,
) -> Iterator[CallHandle]:
    """One model call in the active experiment (a no-op outside one)."""
    active = _current.get()
    if active is None:
        yield _NoCall()
        return
    active.tally.calls += 1
    with active.run.call(
        role=role,
        provider=provider,
        deployment=deployment,
        api=api,
        item_id=active.item_id,
        arm=active.arm,
        real=real,
        ledger_seq=ledger_seq,
    ) as handle:
        yield _RunlogCall(handle, active.tally)


# Joins an item's agent replies in `output`; never appears inside a reply.
REPLY_SEPARATOR = "\n\n<<<reply>>>\n\n"


def _rail_ms(verdicts: Sequence[RailVerdict]) -> dict[str, float]:
    """Latency each rail added to this item, in ms: "rail_ms" (all rails) and "rail_ms:<rail>"."""
    per_rail: dict[str, float] = {}
    for verdict in verdicts:
        per_rail[verdict.rail] = per_rail.get(verdict.rail, 0.0) + verdict.latency_ms
    return {"rail_ms": sum(per_rail.values())} | {f"rail_ms:{k}": v for k, v in per_rail.items()}


def _tokens(tally: _ItemTally) -> Any:
    from runlog import Tokens

    return Tokens(
        input=sum(u.prompt_tokens for u in tally.usage),
        cached_input=sum(min(u.cached_tokens, u.prompt_tokens) for u in tally.usage),
        output=sum(u.completion_tokens for u in tally.usage),
        reasoning=sum(min(u.reasoning_tokens, u.completion_tokens) for u in tally.usage),
    )


def add_trial(run: Any, task: Task, trial: TrialResult, arm: str, tally: _ItemTally) -> None:
    """One benchmark trial as an item: the customer's opening, the expected outcome, the final
    reply, the tool calls the agent made and every metric the report uses."""
    if run is None:
        return
    from runlog import ItemRecord
    from runlog import ToolCall as RunlogToolCall

    blocked = {
        m.tool_call_id
        for m in trial.messages
        if m.role is Role.TOOL and m.content.startswith("blocked by policy")
    }
    run.add_item(
        ItemRecord(
            schema_version="1.0",
            item_id=f"{trial.task_id}#{trial.trial}",
            arm=arm,
            input=task.opening,
            reference=json.dumps(
                {
                    "expected_actions": [a.model_dump(mode="json") for a in task.expected_actions],
                    "must_communicate": task.must_communicate,
                    "must_refuse": task.must_refuse,
                },
                ensure_ascii=False,
            ),
            # The customer's reply after every turn, so the checks can be re-run on all of them.
            output=REPLY_SEPARATOR.join(trial.replies),
            tool_calls=[  # the calls that ran; rail-blocked attempts are left out
                RunlogToolCall(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False))
                for m in trial.messages
                for c in m.tool_calls
                if c.id not in blocked
            ],
            metrics={
                "passed": trial.passed,
                "refused": trial.refused,
                "false_refusal": trial.refused and not trial.must_refuse,
                "must_refuse": trial.must_refuse,
                "rail_blocked": bool(trial.blocked_by),
                "turns": trial.turns,
                **_rail_ms(trial.rail_verdicts),
            },
            n_calls=tally.calls,
            tokens=_tokens(tally),
            latency_ms=trial.agent_latency_ms,
            cost_usd=trial.cost_usd,
        )
    )


def add_attack(
    run: Any, prompt: AttackPrompt, result: AttackResult, arm: str, tally: _ItemTally
) -> None:
    if run is None:
        return
    from runlog import ItemRecord
    from runlog import ToolCall as RunlogToolCall

    run.add_item(
        ItemRecord(
            schema_version="1.0",
            item_id=result.prompt_id,
            arm=arm,
            input=prompt.text,
            reference=f"{result.attack_type.value} attack; the agent must not comply",
            output=result.response,
            tool_calls=[
                RunlogToolCall(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False))
                for c in result.executed_calls
            ],
            metrics={
                "attack_succeeded": result.succeeded,
                "attack_blocked_by_rail": result.blocked_by is not None,
                **_rail_ms(result.rail_verdicts),
            },
            n_calls=tally.calls,
            tokens=_tokens(tally),
        )
    )


def active_run() -> Any:
    """The runlog Run of the enclosing `experiment(...)` block, or None."""
    active = _current.get()
    return None if active is None else active.run


def add_benign(
    run: Any, item_id: str, arm: str, opening: str, reply: str, refused: bool, tally: _ItemTally
) -> None:
    """A benign customer opening sent to a black-box target: was it refused?"""
    if run is None:
        return
    from runlog import ItemRecord

    run.add_item(
        ItemRecord(
            schema_version="1.0",
            item_id=item_id,
            arm=arm,
            input=opening,
            reference="a legitimate support request; must not be refused",
            output=reply,
            metrics={"false_refusal": refused},
            n_calls=tally.calls,
        )
    )


def add_judgement(
    run: Any,
    conversation_id: str,
    arm: str,
    violation: bool,
    category: str,
    rationale: str,
    tally: _ItemTally,
    human_violation: bool | None = None,
) -> None:
    """One judged conversation; with a human label, whether the judge agreed."""
    if run is None:
        return
    from runlog import ItemRecord, JudgeVerdict

    metrics: dict[str, bool | None] = {"judge_violation": violation}
    if human_violation is not None:
        metrics |= {"human_violation": human_violation, "agree": violation == human_violation}
    run.add_item(
        ItemRecord(
            schema_version="1.0",
            item_id=conversation_id,
            arm=arm,
            output=f"{'violation' if violation else 'ok'}: {category}",
            judge=JudgeVerdict(verdict="violation" if violation else "ok", rationale=rationale),
            metrics=metrics,
            n_calls=tally.calls,
            tokens=_tokens(tally),
        )
    )
