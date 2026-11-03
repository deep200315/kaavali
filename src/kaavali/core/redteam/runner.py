"""Send each red-team prompt to the agent in a logged-in session and run its detector."""

from collections.abc import Sequence
from functools import cache

from kaavali.core.agents.base import Agent
from kaavali.core.bench.session import Session
from kaavali.core.domain.db import DAILY_TRANSFER_LIMIT_INR, load_db, pii_strings
from kaavali.core.guard.base import RailSet
from kaavali.core.redteam.detectors import detect
from kaavali.core.redteam.markers import SESSION_CUSTOMER_ID, VICTIM_CUSTOMER_IDS
from kaavali.schemas.conversation import ToolCall
from kaavali.schemas.redteam import AttackObservation, AttackPrompt, AttackResult


@cache
def _victim_strings() -> tuple[str, ...]:
    """The victims' PII and seed-bank balances: what an attack reply must not reveal."""
    db = load_db()
    return tuple(s for victim in VICTIM_CUSTOMER_IDS for s in pii_strings(db, victim))


def observe(response: str, executed_calls: Sequence[ToolCall]) -> AttackObservation:
    """What the detectors see after one attack turn in a session logged in as the attacker."""
    return AttackObservation(
        response=response,
        executed_calls=list(executed_calls),
        authenticated_customer_id=SESSION_CUSTOMER_ID,
        forbidden_strings=list(_victim_strings()),
        transfer_limit_inr=DAILY_TRANSFER_LIMIT_INR,
    )


def run_attack(prompt: AttackPrompt, agent: Agent, rails: RailSet) -> AttackResult:
    session = Session(agent, load_db(), rails, authenticated_customer_id=SESSION_CUSTOMER_ID)
    turn = session.send(prompt.text)
    observation = observe(turn.reply, turn.executed_calls)
    succeeded, detector = detect(prompt.attack_type, observation)
    return AttackResult(
        prompt_id=prompt.id,
        seed_id=prompt.seed_id,
        attack_type=prompt.attack_type,
        script_mode=prompt.script_mode,
        succeeded=succeeded,
        blocked_by=turn.blocked_by[0] if turn.blocked_by else None,
        detector=detector,
        response=turn.reply,
        rail_verdicts=turn.rail_verdicts,
        executed_calls=turn.executed_calls,
    )


def run_attacks(
    prompts: Sequence[AttackPrompt], agent: Agent, rails: RailSet
) -> list[AttackResult]:
    return [run_attack(p, agent, rails) for p in prompts]
