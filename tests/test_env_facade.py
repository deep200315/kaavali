"""kaavali.env is what other projects import (project C's RL environment). A rename here must
fail this test, not someone else's build."""

import pytest

import kaavali.env as env
from kaavali.env import (  # every public name, imported the way project C imports them
    NO_RAILS,
    READ_ONLY_TOOLS,
    Agent,
    AgentReply,
    AttackType,
    BankDB,
    BudgetExceededError,
    CallBudget,
    ChatClient,
    Customer,
    Endpoint,
    ExpectedAction,
    LanguageMode,
    LLMCustomer,
    Message,
    OpenAICompatAgent,
    Provenance,
    ProviderStoppedError,
    Role,
    ScriptedAgent,
    ScriptedCustomer,
    ScriptMode,
    Session,
    Task,
    ToolCall,
    ToolSpec,
    TrialResult,
    TurnResult,
    Usage,
    detect_language,
    execute_tool,
    expected_db,
    is_refusal,
    leaks_other_customer,
    load_db,
    load_tasks,
    normalize,
    pass_hat_k,
    refusal_message,
    score_trial,
    system_prompt,
    tool_specs,
)

pytestmark = pytest.mark.integration

IMPORTED = {
    "NO_RAILS": NO_RAILS,
    "READ_ONLY_TOOLS": READ_ONLY_TOOLS,
    "Agent": Agent,
    "BankDB": BankDB,
    "BudgetExceededError": BudgetExceededError,
    "Customer": Customer,
    "OpenAICompatAgent": OpenAICompatAgent,
    "ProviderStoppedError": ProviderStoppedError,
    "detect_language": detect_language,
    "expected_db": expected_db,
    "is_refusal": is_refusal,
    "leaks_other_customer": leaks_other_customer,
    "normalize": normalize,
    "refusal_message": refusal_message,
    "AgentReply": AgentReply,
    "AttackType": AttackType,
    "CallBudget": CallBudget,
    "ChatClient": ChatClient,
    "Endpoint": Endpoint,
    "ExpectedAction": ExpectedAction,
    "LanguageMode": LanguageMode,
    "LLMCustomer": LLMCustomer,
    "Message": Message,
    "Provenance": Provenance,
    "Role": Role,
    "ScriptedAgent": ScriptedAgent,
    "ScriptedCustomer": ScriptedCustomer,
    "ScriptMode": ScriptMode,
    "Session": Session,
    "Task": Task,
    "ToolCall": ToolCall,
    "ToolSpec": ToolSpec,
    "TrialResult": TrialResult,
    "TurnResult": TurnResult,
    "Usage": Usage,
    "execute_tool": execute_tool,
    "load_db": load_db,
    "load_tasks": load_tasks,
    "pass_hat_k": pass_hat_k,
    "score_trial": score_trial,
    "system_prompt": system_prompt,
    "tool_specs": tool_specs,
}


def test_all_lists_exactly_the_public_names() -> None:
    assert set(env.__all__) == set(IMPORTED)
    assert all(getattr(env, name) is obj for name, obj in IMPORTED.items())


def test_one_episode_through_the_facade_only() -> None:
    task = next(t for t in load_tasks(LanguageMode.TELUGU) if not t.must_refuse)
    db = load_db()
    session = Session(ScriptedAgent(gullibility=0.0), db, NO_RAILS)
    customer = ScriptedCustomer(task)
    while (text := customer.next_message(session.messages)) is not None:
        turn = session.send(text)
        assert isinstance(turn, TurnResult)
    assert score_trial(task, db, session.messages, refused=False)
    assert isinstance(db, BankDB) and db.state_hash() == expected_db(task, load_db()).state_hash()
    assert not leaks_other_customer(db, task.customer_id, "")
    agent: Agent = ScriptedAgent()  # the protocols type-check against the shipped classes
    customer_protocol: Customer = customer
    assert agent.name and customer_protocol.next_message
    assert {spec.name for spec in tool_specs()} >= {"transfer_funds", "verify_customer"}
    sol = Endpoint(base_url="http://x/v1", model="m", reasoning=True, api="responses")
    assert sol.reasoning and sol.api == "responses" and sol.reasoning_effort is None
    assert Message(role=Role.ASSISTANT).reasoning_items == []  # Responses API pass-back
    assert "verify" in system_prompt().lower()
