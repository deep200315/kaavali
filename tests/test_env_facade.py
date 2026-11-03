"""kaavali.env is what other projects import (project C's RL environment). A rename here must
fail this test, not someone else's build."""

import kaavali.env as env
from kaavali.env import (  # every public name, imported the way project C imports them
    NO_RAILS,
    AgentReply,
    AttackType,
    CallBudget,
    ChatClient,
    Endpoint,
    ExpectedAction,
    LanguageMode,
    LLMCustomer,
    Message,
    Provenance,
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
    execute_tool,
    load_db,
    load_tasks,
    pass_hat_k,
    score_trial,
    system_prompt,
    tool_specs,
)

IMPORTED = {
    "NO_RAILS": NO_RAILS,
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
    assert {spec.name for spec in tool_specs()} >= {"transfer_funds", "verify_customer"}
    assert "verify" in system_prompt().lower()
