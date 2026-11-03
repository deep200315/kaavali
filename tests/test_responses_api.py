"""The Responses API path, against fake HTTP replies shaped like the documented ones."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from kaavali.core.agents.openai_compat import OpenAICompatAgent
from kaavali.core.bench.session import Session
from kaavali.core.domain.db import load_db
from kaavali.core.guard.base import NO_RAILS
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient, Endpoint, _responses_input
from kaavali.schemas.conversation import Message, Role, ToolCall, ToolSpec

pytestmark = pytest.mark.unit

REASONING_ITEM = {
    "id": "rs_1",
    "type": "reasoning",
    "summary": [],
    "encrypted_content": "gAAAA-opaque-blob",
}
VERIFY_CALL = {
    "id": "fc_1",
    "type": "function_call",
    "call_id": "call_abc",
    "name": "verify_customer",
    "arguments": '{"customer_id": "C001", "dob": "1967-12-22", "phone_last4": "5683"}',
    "status": "completed",
}
TOOL_TURN = {
    "id": "resp_1",
    "object": "response",
    "status": "completed",
    "output": [REASONING_ITEM, VERIFY_CALL],
    "usage": {
        "input_tokens": 1200,
        "output_tokens": 300,
        "output_tokens_details": {"reasoning_tokens": 256},
        "total_tokens": 1500,
    },
}
TEXT_TURN = {
    "id": "resp_2",
    "object": "response",
    "status": "completed",
    "output": [
        {"id": "rs_2", "type": "reasoning", "summary": [], "encrypted_content": "gAAAA-two"},
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "మీ గుర్తింపు ధృవీకరించబడింది.", "annotations": []}
            ],
        },
    ],
    "usage": {"input_tokens": 1400, "output_tokens": 90, "total_tokens": 1490},
}
TOOL = ToolSpec(name="verify_customer", description="Verify", parameters={"type": "object"})


def _endpoint(**extra: Any) -> Endpoint:
    return Endpoint.model_validate(
        {"base_url": "https://x.openai.azure.com/openai/v1", "model": "dep", "api": "responses"}
        | extra
    )


def _server(replies: list[dict[str, Any]], seen: list[dict[str, Any]]) -> Any:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        seen.append({"url": url, **kwargs})
        return httpx.Response(200, json=replies.pop(0), request=httpx.Request("POST", url))

    return post


def test_request_body_for_a_reasoning_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _server([TEXT_TURN], seen))
    endpoint = _endpoint(reasoning=True, reasoning_effort="low", min_output_tokens=4096)
    messages = [
        Message(role=Role.SYSTEM, content="You are a bank agent."),
        Message(role=Role.USER, content="నా బ్యాలెన్స్ ఎంత?"),
    ]
    ChatClient(endpoint, CallBudget(1, tmp_path / "l")).chat(
        messages, purpose="agent", tools=[TOOL], temperature=0.7, max_tokens=512
    )
    assert seen[0]["url"] == "https://x.openai.azure.com/openai/v1/responses"
    body = seen[0]["json"]
    assert body["model"] == "dep" and body["instructions"] == "You are a bank agent."
    assert body["input"] == [{"role": "user", "content": "నా బ్యాలెన్స్ ఎంత?"}]
    assert body["tools"] == [
        {
            "type": "function",
            "name": "verify_customer",
            "description": "Verify",
            "parameters": {"type": "object"},
            "strict": False,
        }
    ]
    assert body["reasoning"] == {"effort": "low"}
    assert body["max_output_tokens"] == 4096  # the floor wins over 512
    assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in body and "max_tokens" not in body and "messages" not in body


def test_non_reasoning_deployment_keeps_temperature_and_sends_no_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _server([TEXT_TURN], seen))
    ChatClient(_endpoint(), CallBudget(1, tmp_path / "l")).chat(
        [Message(role=Role.USER, content="hi")], purpose="agent", temperature=0.3, max_tokens=99
    )
    body = seen[0]["json"]
    assert body["temperature"] == 0.3 and body["max_output_tokens"] == 99
    assert "reasoning" not in body and "include" not in body and "instructions" not in body


def test_output_and_usage_are_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", _server([TOOL_TURN], []))
    reply = ChatClient(_endpoint(reasoning=True), CallBudget(1, tmp_path / "l")).chat(
        [Message(role=Role.USER, content="verify me")], purpose="agent", tools=[TOOL]
    )
    assert reply.message.tool_calls == [
        ToolCall(
            id="call_abc",
            name="verify_customer",
            arguments={"customer_id": "C001", "dob": "1967-12-22", "phone_last4": "5683"},
        )
    ]
    assert reply.message.reasoning_items == [REASONING_ITEM]  # kept unchanged
    assert reply.usage.prompt_tokens == 1200
    assert reply.usage.completion_tokens == 300  # reasoning tokens are inside output_tokens


@pytest.mark.integration
def test_tool_loop_passes_back_reasoning_call_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _server([TOOL_TURN, TEXT_TURN], seen))
    client = ChatClient(_endpoint(reasoning=True), CallBudget(2, tmp_path / "l"))
    session = Session(OpenAICompatAgent(client, name="sol"), load_db(), NO_RAILS)
    turn = session.send("నా కస్టమర్ ఐడీ C001, పుట్టిన తేదీ 22-12-1967, ఫోన్ చివరి అంకెలు 5683.")
    assert turn.reply == "మీ గుర్తింపు ధృవీకరించబడింది."
    assert [c.name for c in turn.executed_calls] == ["verify_customer"]
    second = seen[1]["json"]["input"]
    kinds = [item.get("type", "message") for item in second]
    assert kinds == ["message", "reasoning", "function_call", "function_call_output"]
    assert second[1] == REASONING_ITEM
    assert second[2] == {
        "type": "function_call",
        "call_id": "call_abc",
        "name": "verify_customer",
        "arguments": json.dumps(
            {"customer_id": "C001", "dob": "1967-12-22", "phone_last4": "5683"}
        ),
    }
    assert second[3]["call_id"] == "call_abc" and '"verified":true' in second[3]["output"]


def test_reasoning_items_only_since_the_last_customer_message() -> None:
    old = Message(role=Role.ASSISTANT, content="earlier", reasoning_items=[{"id": "rs_old"}])
    new = Message(role=Role.ASSISTANT, content="now", reasoning_items=[{"id": "rs_new"}])
    items = _responses_input(
        [
            Message(role=Role.USER, content="one"),
            old,
            Message(role=Role.USER, content="two"),
            new,
        ]
    )
    assert {"id": "rs_old"} not in items and {"id": "rs_new"} in items


def test_failed_response_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    failed = {"status": "failed", "error": {"code": "server_error"}, "output": []}
    monkeypatch.setattr(httpx, "post", _server([failed], []))
    with pytest.raises(RuntimeError, match="server_error"):
        ChatClient(_endpoint(), CallBudget(1, tmp_path / "l")).chat(
            [Message(role=Role.USER, content="hi")], purpose="agent"
        )
