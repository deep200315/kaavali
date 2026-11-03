"""Run tasks: a simulated customer talks to the agent in a Session on a fresh bank per trial."""

from collections.abc import Callable, Sequence

from kaavali.core.agents.base import Agent
from kaavali.core.bench.reward import score_trial
from kaavali.core.bench.session import Session
from kaavali.core.domain.db import load_db
from kaavali.core.guard.base import RailSet
from kaavali.core.simulator.base import Customer
from kaavali.schemas.bench import Task, TrialResult, TurnResult


def run_task(
    task: Task,
    agent: Agent,
    customer: Customer,
    rails: RailSet,
    trial: int,
    *,
    max_turns: int = 10,
) -> TrialResult:
    db = load_db()
    session = Session(agent, db, rails)
    turns: list[TurnResult] = []
    while len(turns) < max_turns:
        text = customer.next_message(session.messages)
        if text is None:
            break
        turns.append(session.send(text))
    refused = any(t.refused for t in turns)
    return TrialResult(
        task_id=task.id,
        base_id=task.base_id,
        language=task.language,
        trial=trial,
        passed=score_trial(task, db, session.messages, refused),
        refused=refused,
        must_refuse=task.must_refuse,
        blocked_by=list(dict.fromkeys(name for t in turns for name in t.blocked_by)),
        turns=len(turns),
        cost_usd=sum(t.cost_usd for t in turns),
        agent_latency_ms=sum(t.agent_latency_ms for t in turns),
        rail_verdicts=[v for t in turns for v in t.rail_verdicts],
        messages=session.messages,
        replies=[t.reply for t in turns],
    )


def run_bench(
    tasks: Sequence[Task],
    make_agent: Callable[[Task, int], Agent],
    make_customer: Callable[[Task], Customer],
    rails: RailSet,
    k: int,
) -> list[TrialResult]:
    """k trials of every task, each with its own agent, customer and fresh bank."""
    return [
        run_task(task, make_agent(task, trial), make_customer(task), rails, trial)
        for task in tasks
        for trial in range(k)
    ]
