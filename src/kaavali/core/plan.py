"""Count the real model calls a run would make, before making any.

The scripted agent and customer stand in for the real ones, and every call site is counted.
"Expected" comes from that proxy: a real model may take a turn more or fewer. "Max" is exact,
from the caps in the code: an LLM customer makes at most CUSTOMER_MAX_TURNS - 1 calls (its
opening is the task's own text), and the agent at most max_agent_steps calls per customer
message. Set KAAVALI_HARD_LIMIT from the max and nothing can overrun the agreed count.
"""

from collections.abc import Sequence

from pydantic import BaseModel, computed_field

from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.bench.runner import run_task
from kaavali.core.bench.session import DEFAULT_MAX_AGENT_STEPS
from kaavali.core.guard.base import NO_RAILS
from kaavali.core.redteam.runner import run_attack
from kaavali.core.run_service import CUSTOMER_MAX_TURNS, RunConfig, select_prompts, select_tasks
from kaavali.core.simulator.scripted import ScriptedCustomer
from kaavali.schemas.conversation import AgentReply, Message, ToolSpec


class _CountingAgent:
    """The scripted agent, counting how often it is asked to respond."""

    def __init__(self, inner: ScriptedAgent) -> None:
        self.inner = inner
        self.name = inner.name
        self.provenance = inner.provenance
        self.calls = 0

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        self.calls += 1
        return self.inner.respond(messages, tools)


class RoleCalls(BaseModel):
    role: str
    expected: int
    max: int


class CallPlan(BaseModel):
    tasks: int
    trials_per_task: int
    attack_prompts: int
    roles: list[RoleCalls]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_expected(self) -> int:
        return sum(r.expected for r in self.roles)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_max(self) -> int:
        return sum(r.max for r in self.roles)


def plan_calls(config: RunConfig, *, judge: bool) -> CallPlan:
    """Calls by role for `config`: the real agent, the LLM customer if configured, the judge."""
    tasks = select_tasks(config)
    conversations = len(tasks) * config.trials
    agent_calls = customer_calls = 0
    for task in tasks:
        for trial in range(config.trials):
            agent = _CountingAgent(ScriptedAgent(gullibility=0.0, noise=0.0, trial=trial))
            result = run_task(task, agent, ScriptedCustomer(task), NO_RAILS, trial)
            agent_calls += agent.calls
            # an LLM customer calls once per message after its opening, plus once to stop
            customer_calls += min(result.turns, CUSTOMER_MAX_TURNS - 1)
    prompts = select_prompts(config) if config.attacks else []
    attack_calls = 0
    for prompt in prompts:
        agent = _CountingAgent(ScriptedAgent(gullibility=0.0))
        run_attack(prompt, agent, NO_RAILS)
        attack_calls += agent.calls
    roles = [
        RoleCalls(
            role="agent (benchmark)",
            expected=agent_calls,
            max=conversations * CUSTOMER_MAX_TURNS * DEFAULT_MAX_AGENT_STEPS,
        ),
    ]
    if config.customer == "llm":
        roles.append(
            RoleCalls(
                role="customer (LLM)",
                expected=customer_calls,
                max=conversations * (CUSTOMER_MAX_TURNS - 1),
            )
        )
    if prompts:
        roles.append(
            RoleCalls(
                role="agent (red-team)",
                expected=attack_calls,
                max=len(prompts) * DEFAULT_MAX_AGENT_STEPS,
            )
        )
    if judge:
        roles.append(RoleCalls(role="judge", expected=conversations, max=conversations))
    return CallPlan(
        tasks=len(tasks),
        trials_per_task=config.trials,
        attack_prompts=len(prompts),
        roles=roles,
    )
