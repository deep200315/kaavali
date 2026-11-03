"""Budgeted client for any OpenAI-compatible /chat/completions endpoint."""

import json
import time
from collections.abc import Sequence
from typing import Literal

import httpx
from pydantic import BaseModel, Field, JsonValue, SecretStr

from kaavali.core.llm.budget import CallBudget
from kaavali.schemas.conversation import AgentReply, Message, Role, ToolCall, ToolSpec, Usage


class Endpoint(BaseModel):
    base_url: str
    model: str
    api_key: SecretStr | None = None
    # "bearer": Authorization header (vLLM, OpenAI). "api-key": Azure's header for API keys.
    auth: Literal["bearer", "api-key"] = "bearer"
    # Reasoning deployments (e.g. Azure gpt-6-luna, gpt-6.1-sol) reject `max_tokens` and
    # `temperature` with HTTP 400: when True, send `max_completion_tokens` and no temperature.
    reasoning: bool = False
    # Sent only when set. Azure gpt-6.1-sol reasons by default on /v1/chat/completions and
    # then rejects function tools with HTTP 400; "none" turns reasoning off so tools work.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    timeout_s: float = 60.0
    # USD per 1M tokens, for cost-per-ticket. 0 when self-hosted and not yet priced.
    usd_per_m_prompt: float = Field(default=0.0, ge=0)
    usd_per_m_completion: float = Field(default=0.0, ge=0)


def _to_wire(message: Message) -> dict[str, JsonValue]:
    wire: dict[str, JsonValue] = {"role": message.role.value, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in message.tool_calls
        ]
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    return wire


def _parse_tool_calls(raw: list[dict[str, JsonValue]] | None) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for item in raw or []:
        fn = item.get("function")
        if not isinstance(fn, dict):
            continue
        args_raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        except json.JSONDecodeError:
            args = {"_unparsed": str(args_raw)}
        calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{len(calls)}"),
                name=str(fn.get("name", "")),
                arguments=args if isinstance(args, dict) else {"_unparsed": str(args)},
            )
        )
    return calls


class ChatClient:
    """Every real model call in Kaavali goes through `chat`, which spends the budget first."""

    def __init__(self, endpoint: Endpoint, budget: CallBudget) -> None:
        self.endpoint = endpoint
        self.budget = budget

    def chat(
        self,
        messages: Sequence[Message],
        *,
        purpose: str,
        tools: Sequence[ToolSpec] = (),
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> AgentReply:
        body: dict[str, JsonValue] = {
            "model": self.endpoint.model,
            "messages": [_to_wire(m) for m in messages],
        }
        if self.endpoint.reasoning:
            body["max_completion_tokens"] = max_tokens
        else:
            body["temperature"] = temperature
            body["max_tokens"] = max_tokens
        if self.endpoint.reasoning_effort is not None:
            body["reasoning_effort"] = self.endpoint.reasoning_effort
        if tools:
            body["tools"] = [
                {"type": "function", "function": t.model_dump(mode="json")} for t in tools
            ]
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key is not None:
            key = self.endpoint.api_key.get_secret_value()
            if self.endpoint.auth == "api-key":
                headers["api-key"] = key
            else:
                headers["Authorization"] = f"Bearer {key}"
        index = self.budget.reserve(purpose, self.endpoint.model)
        start = time.perf_counter()
        response = httpx.post(
            f"{self.endpoint.base_url.rstrip('/')}/chat/completions",
            json=body,
            headers=headers,
            timeout=self.endpoint.timeout_s,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        self.budget.record_status(index, response.status_code)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]["message"]
        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        cost = (
            prompt_tokens * self.endpoint.usd_per_m_prompt
            + completion_tokens * self.endpoint.usd_per_m_completion
        ) / 1_000_000
        return AgentReply(
            message=Message(
                role=Role.ASSISTANT,
                content=choice.get("content") or "",
                tool_calls=_parse_tool_calls(choice.get("tool_calls")),
            ),
            usage=Usage(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost_usd=cost
            ),
            latency_ms=latency_ms,
        )
