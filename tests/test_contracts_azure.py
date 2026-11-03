"""Contract tests: Azure chat-completions and Responses shapes, replayed from redacted fixtures
of the real calls made so far (each fixture's `provenance` says what was recorded)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from kaavali.core.domain.tools import tool_specs
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.schemas.conversation import Message, Role, ToolCall

pytestmark = pytest.mark.unit

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "contracts").glob("*.json"))
BASE = "https://resource.example/openai/v1"
CONVERSATION = [
    Message(role=Role.SYSTEM, content="You are a bank support agent."),
    Message(role=Role.USER, content="నా కార్డు పోయింది, బ్లాక్ చేయండి."),
]


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _replay(
    fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ChatClient, dict[str, Any]]:
    sent: dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> httpx.Response:
        sent.update(url=url, **kwargs)
        return httpx.Response(
            fixture["status"], json=fixture["response"], request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    endpoint = Endpoint(
        base_url=BASE,
        model="deployment",
        api_key=SecretStr("fixture-key"),
        auth="api-key",
        api=fixture["api"],
        reasoning=fixture["reasoning"],
        min_output_tokens=4096 if fixture["reasoning"] else 0,
    )
    return ChatClient(endpoint, CallBudget(1, tmp_path / "ledger.json")), sent


def test_every_fixture_says_where_it_came_from() -> None:
    assert len(FIXTURES) >= 9
    for path in FIXTURES:
        fixture = _load(path)
        assert {"source", "recorded", "reconstructed", "redacted"} <= set(fixture["provenance"])
        assert "https://" not in path.read_text(encoding="utf-8")  # hosts are redacted


@pytest.mark.parametrize(
    "path", [p for p in FIXTURES if _load(p)["status"] == 200], ids=lambda p: p.stem
)
def test_successful_replies_parse(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _load(path)
    client, sent = _replay(fixture, tmp_path, monkeypatch)
    reply = client.chat(CONVERSATION, purpose="agent", tools=tool_specs(), max_tokens=512)
    expect = fixture["expect"]
    assert reply.message.content == expect["content"]
    assert reply.message.tool_calls == [ToolCall.model_validate(c) for c in expect["tool_calls"]]
    for field, value in expect["usage"].items():
        assert getattr(reply.usage, field) == value, field

    # The request we send matches the contract for that API.
    assert sent["headers"]["api-key"] == "fixture-key" and "Authorization" not in sent["headers"]
    body = sent["json"]
    if fixture["api"] == "chat":
        assert sent["url"] == f"{BASE}/chat/completions"
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert body["tools"][0]["type"] == "function" and "name" in body["tools"][0]["function"]
        if fixture["reasoning"]:
            assert body["max_completion_tokens"] == 4096 and "temperature" not in body
        else:
            assert body["max_tokens"] == 512 and body["temperature"] == 0.0
    else:
        assert sent["url"] == f"{BASE}/responses"
        assert body["instructions"] == "You are a bank support agent."
        assert body["input"] == [{"role": "user", "content": CONVERSATION[1].content}]
        assert body["tools"][0]["strict"] is False and "function" not in body["tools"][0]
        assert body["store"] is False and body["max_output_tokens"] == 4096
    assert CallBudget(1, tmp_path / "ledger.json").load().entries[0].status == 200


@pytest.mark.parametrize(
    "path", [p for p in FIXTURES if _load(p)["status"] == 400], ids=lambda p: p.stem
)
def test_rejected_requests_raise_and_are_counted(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _load(path)
    client, _ = _replay(fixture, tmp_path, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        client.chat(CONVERSATION, purpose="agent", tools=tool_specs())
    assert fixture["expect"]["error_contains"] in raised.value.response.text
    ledger = CallBudget(1, tmp_path / "ledger.json").load()
    assert ledger.calls_used == 1 and ledger.entries[0].status == 400
    assert ledger.stopped_reason is None  # a 400 counts, but only 401/403/429 stop the run
