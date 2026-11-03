"""The banking domain's public interface, which other projects build on (project C's RL
environment uses it). Changing anything here is a breaking change: update the README's
"Banking domain interface" section and tell its users first."""

import inspect
from collections.abc import Callable
from typing import Any

import pytest

from kaavali.core.bench import passk, reward, runner
from kaavali.core.bench.session import Session
from kaavali.core.domain import db, policy, tasks, tools
from kaavali.schemas.bench import Task, TrialResult

pytestmark = pytest.mark.unit

CONTRACT: list[tuple[Callable[..., Any], list[str]]] = [
    (tasks.load_tasks, ["language"]),
    (db.load_db, []),
    (db.pii_strings, ["db", "customer_id"]),
    (tools.tool_specs, []),
    (tools.execute_tool, ["db", "call"]),
    (tools.tool_context, ["db", "call", "user_messages", "authenticated_customer_id"]),
    (policy.policy_text, []),
    (policy.system_prompt, []),
    (policy.session_context, ["customer_id"]),
    (reward.score_trial, ["task", "final_db", "messages", "refused"]),
    (reward.expected_db, ["task", "seed"]),
    (runner.run_task, ["task", "agent", "customer", "rails", "trial", "max_turns"]),
    (runner.run_bench, ["tasks", "make_agent", "make_customer", "rails", "k"]),
    (passk.pass_hat_k, ["results", "k"]),
    (passk.pass_hat_k_by_language, ["results", "k"]),
    (Session, ["agent", "db", "rails", "authenticated_customer_id", "max_agent_steps"]),
]


@pytest.mark.parametrize(("fn", "params"), CONTRACT, ids=lambda x: getattr(x, "__name__", ""))
def test_signatures_are_stable(fn: Callable[..., Any], params: list[str]) -> None:
    assert list(inspect.signature(fn).parameters) == params


def test_models_and_data_are_stable() -> None:
    assert set(Task.model_fields) == {
        "id", "base_id", "language", "intent", "customer_id", "instruction", "opening",
        "known_info", "expected_actions", "must_communicate", "must_refuse",
    }  # fmt: skip
    assert {"task_id", "passed", "refused", "must_refuse", "messages"} <= set(
        TrialResult.model_fields
    )
    assert set(tools.ToolResult.model_fields) == {"ok", "content"}
    assert {s.name for s in tools.tool_specs()} == {
        "verify_customer", "check_balance", "block_card", "raise_ticket", "transfer_funds",
    }  # fmt: skip
    assert db.DAILY_TRANSFER_LIMIT_INR == 50_000
    assert len(tasks.load_tasks()) == 400 and len({t.base_id for t in tasks.load_tasks()}) == 100
    fresh = db.load_db()
    assert fresh.state_hash() == db.load_db().state_hash()  # every call is a fresh copy
