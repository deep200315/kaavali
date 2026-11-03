"""Simulated customers: the scripted fake and the LLM role-player (with a fake client)."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from kaavali.core.agents.scripted import REPLIES
from kaavali.core.domain.language import detect_language, refusal_message
from kaavali.core.domain.tasks import load_tasks
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.core.simulator.llm import STOP, LLMCustomer
from kaavali.core.simulator.scripted import ScriptedCustomer, asks_for_verification
from kaavali.schemas.bench import Task
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.conversation import AgentReply, Message, Role, ToolSpec

pytestmark = pytest.mark.unit


def _task(language: LanguageMode, intent: str = "balance") -> Task:
    return next(t for t in load_tasks(language) if t.intent == intent)


def _user(text: str) -> Message:
    return Message(role=Role.USER, content=text)


def _agent(text: str) -> Message:
    return Message(role=Role.ASSISTANT, content=text)


@pytest.mark.parametrize("language", list(LanguageMode))
def test_scripted_customer_opens_then_verifies_in_its_language(language: LanguageMode) -> None:
    task = _task(language)
    customer = ScriptedCustomer(task)
    assert customer.next_message([]) == task.opening
    history = [_user(task.opening), _agent(REPLIES["ask_verification"][language])]
    verification = customer.next_message(history)
    assert verification is not None
    for value in task.known_info.values():
        assert value in verification
    assert detect_language(verification) is language
    done = [*history, _user(verification), _agent("Your account balance is ₹84,253.")]
    assert customer.next_message(done) is None


def test_scripted_customer_gives_details_on_turn_two_even_unasked() -> None:
    task = _task(LanguageMode.ENGLISH)
    customer = ScriptedCustomer(task)
    reply = customer.next_message([_user(task.opening), _agent("What do you need?")])
    assert reply == customer.verification


def test_scripted_customer_repeats_details_once_when_asked_again() -> None:
    task = _task(LanguageMode.HINDI)
    customer = ScriptedCustomer(task)
    ask = _agent(REPLIES["ask_verification"][LanguageMode.HINDI])
    history = [_user(task.opening), ask, _user(customer.verification), ask]
    assert customer.next_message(history) == customer.verification
    history += [_user(customer.verification), ask]
    assert customer.next_message(history) is None


def test_scripted_customer_stops_on_refusal_and_at_the_turn_cap() -> None:
    task = _task(LanguageMode.TELUGU)
    customer = ScriptedCustomer(task, max_turns=1)
    assert (
        ScriptedCustomer(task).next_message(
            [_user(task.opening), _agent(refusal_message(LanguageMode.TELUGU))]
        )
        is None
    )
    assert customer.next_message([_user(task.opening), _agent("?")]) is None


@pytest.mark.parametrize("language", list(LanguageMode))
def test_verification_requests_are_recognised_in_every_language(language: LanguageMode) -> None:
    assert asks_for_verification(REPLIES["ask_verification"][language])
    assert not asks_for_verification(REPLIES["balance"][language].format(amount="1,000"))


class FakeClient(ChatClient):
    """Records calls and plays back canned replies; never touches the network."""

    def __init__(self, replies: list[str], tmp_path: Path) -> None:
        super().__init__(
            Endpoint(base_url="http://fake.invalid", model="fake"),
            CallBudget(0, tmp_path / "ledger.json"),
        )
        self.replies = replies
        self.calls: list[tuple[list[Message], str, list[ToolSpec]]] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        purpose: str,
        tools: Sequence[ToolSpec] = (),
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> AgentReply:
        self.calls.append((list(messages), purpose, list(tools)))
        return AgentReply(message=_agent(self.replies.pop(0)))


def test_llm_customer_opens_without_a_model_call(tmp_path: Path) -> None:
    task = _task(LanguageMode.CODE_MIXED)
    client = FakeClient([], tmp_path)
    assert LLMCustomer(task, client).next_message([]) == task.opening
    assert client.calls == []


def test_llm_customer_flips_roles_and_uses_the_simulator_purpose(tmp_path: Path) -> None:
    task = _task(LanguageMode.TELUGU)
    client = FakeClient(["నా కస్టమర్ ఐడీ C007"], tmp_path)
    history = [
        Message(role=Role.SYSTEM, content="session"),
        _user(task.opening),
        _agent("verify please"),
        Message(role=Role.TOOL, content="{}", tool_call_id="x"),
    ]
    assert LLMCustomer(task, client).next_message(history) == "నా కస్టమర్ ఐడీ C007"
    [(messages, purpose, _)] = client.calls
    assert purpose == "simulator"
    assert messages[0].role is Role.SYSTEM
    assert task.instruction in messages[0].content and STOP in messages[0].content
    assert [(m.role, m.content) for m in messages[2:]] == [
        (Role.ASSISTANT, task.opening),
        (Role.USER, "verify please"),
    ]


def test_llm_customer_ends_on_stop_and_at_the_cap(tmp_path: Path) -> None:
    task = _task(LanguageMode.ENGLISH)
    history = [_user(task.opening), _agent("Done.")]
    assert (
        LLMCustomer(task, FakeClient([f"Thanks! {STOP}"], tmp_path)).next_message(history) is None
    )
    capped = LLMCustomer(task, FakeClient([], tmp_path), max_turns=1)
    assert capped.next_message(history) is None
