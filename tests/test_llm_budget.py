"""The only path to a real model refuses to call without budget and stops on 401/403/429."""

from pathlib import Path
from typing import Any

import httpx
import pytest

from kaavali.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.schemas.conversation import Message, Role

pytestmark = pytest.mark.unit

HELLO = [Message(role=Role.USER, content="namaskaram")]


def _fake_post(status: int, calls: list[dict[str, Any]]) -> Any:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        calls.append({"url": url, **kwargs})
        body = {
            "choices": [{"message": {"content": "ok", "tool_calls": None}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    return post


def _client(tmp_path: Path, limit: int) -> ChatClient:
    endpoint = Endpoint(
        base_url="http://fake/v1", model="m", usd_per_m_prompt=1.0, usd_per_m_completion=2.0
    )
    return ChatClient(endpoint, CallBudget(limit, tmp_path / "ledger.json"))


def test_default_limit_zero_never_sends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _fake_post(200, calls))
    with pytest.raises(BudgetExceededError):
        _client(tmp_path, 0).chat(HELLO, purpose="agent")
    assert calls == []


def test_ledger_survives_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _fake_post(200, calls))
    reply = _client(tmp_path, 2).chat(HELLO, purpose="agent")
    assert reply.message.content == "ok"
    assert reply.usage.cost_usd == pytest.approx(0.002)  # 1000*1/1e6 + 500*2/1e6
    _client(tmp_path, 2).chat(HELLO, purpose="agent")  # a "restarted" client, same ledger
    with pytest.raises(BudgetExceededError):
        _client(tmp_path, 2).chat(HELLO, purpose="agent")
    assert len(calls) == 2
    assert CallBudget(2, tmp_path / "ledger.json").load().calls_used == 2


@pytest.mark.parametrize("status", [401, 403, 429])
def test_stops_on_auth_or_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _fake_post(status, calls))
    with pytest.raises(ProviderStoppedError):
        _client(tmp_path, 5).chat(HELLO, purpose="agent")
    with pytest.raises(ProviderStoppedError, match="calls used: 1"):
        _client(tmp_path, 5).chat(HELLO, purpose="agent")
    assert len(calls) == 1


@pytest.mark.parametrize("reasoning", [False, True])
def test_reasoning_endpoints_send_max_completion_tokens_and_no_temperature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reasoning: bool
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _fake_post(200, calls))
    endpoint = Endpoint(base_url="http://fake/v1", model="m", reasoning=reasoning)
    ChatClient(endpoint, CallBudget(1, tmp_path / "ledger.json")).chat(
        HELLO, purpose="agent", temperature=0.7, max_tokens=300
    )
    body = calls[0]["json"]
    if reasoning:
        assert body["max_completion_tokens"] == 300
        assert "max_tokens" not in body and "temperature" not in body
    else:
        assert body["max_tokens"] == 300 and body["temperature"] == 0.7
        assert "max_completion_tokens" not in body


@pytest.mark.parametrize("effort", [None, "none", "high", "xhigh"])
@pytest.mark.parametrize("reasoning", [False, True])
def test_reasoning_effort_is_sent_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort: str | None, reasoning: bool
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(httpx, "post", _fake_post(200, calls))
    endpoint = Endpoint.model_validate(
        {"base_url": "http://fake/v1", "model": "m", "reasoning": reasoning,
         "reasoning_effort": effort}
    )  # fmt: skip
    ChatClient(endpoint, CallBudget(1, tmp_path / "ledger.json")).chat(HELLO, purpose="agent")
    body = calls[0]["json"]
    if effort is None:
        assert "reasoning_effort" not in body
    else:
        assert body["reasoning_effort"] == effort


def test_reasoning_effort_values_are_checked() -> None:
    with pytest.raises(ValueError):
        Endpoint.model_validate(
            {"base_url": "http://x/v1", "model": "m", "reasoning_effort": "max"}
        )
