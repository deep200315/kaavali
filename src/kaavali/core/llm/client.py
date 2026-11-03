"""Budgeted client for any OpenAI-compatible /chat/completions endpoint."""

import json
import time
from collections.abc import Sequence
from typing import Literal

import httpx
from pydantic import BaseModel, Field, JsonValue, SecretStr

from kaavali.core.experiment import CallHandle, record_call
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
    # Sent only when set. Accepted values differ by deployment: Azure gpt-6.1-sol takes
    # low/medium/high/xhigh and rejects "none" (HTTP 400 unsupported_value).
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    # "responses" calls /responses instead of /chat/completions: the route Azure's gpt-6
    # deployments need for function tools while reasoning.
    api: Literal["chat", "responses"] = "chat"
    # Raises every call's output limit to at least this; reasoning tokens count against it.
    min_output_tokens: int = Field(default=0, ge=0)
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


def _detail(usage: dict[str, JsonValue], group: str, field: str) -> int:
    """A nested usage count such as usage.input_tokens_details.cached_tokens; 0 if absent."""
    details = usage.get(group)
    value = details.get(field) if isinstance(details, dict) else None
    return int(value) if isinstance(value, int | float) else 0


def _arguments(raw: JsonValue) -> dict[str, JsonValue]:
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return {"_unparsed": str(raw)}
    return args if isinstance(args, dict) else {"_unparsed": str(args)}


def _responses_input(messages: Sequence[Message]) -> list[JsonValue]:
    """Kaavali messages as Responses API input items (system text goes in `instructions`).

    Reasoning items are passed back only for the turns after the last customer message, as the
    API asks; earlier ones are no longer used by the model.
    """
    last_user = max((i for i, m in enumerate(messages) if m.role is Role.USER), default=-1)
    items: list[JsonValue] = []
    for i, m in enumerate(messages):
        if m.role is Role.SYSTEM:
            continue
        if m.role is Role.TOOL:
            items.append(
                {"type": "function_call_output", "call_id": m.tool_call_id, "output": m.content}
            )
            continue
        if m.role is Role.ASSISTANT and i > last_user:
            items.extend(m.reasoning_items)
        if m.content or not m.tool_calls:
            items.append({"role": m.role.value, "content": m.content})
        items.extend(
            {
                "type": "function_call",
                "call_id": c.id,
                "name": c.name,
                "arguments": json.dumps(c.arguments),
            }
            for c in m.tool_calls
        )
    return items


def _parse_responses_output(output: list[dict[str, JsonValue]]) -> Message:
    texts: list[str] = []
    calls: list[ToolCall] = []
    reasoning: list[dict[str, JsonValue]] = []
    for item in output:
        kind = item.get("type")
        if kind == "message":
            parts = item.get("content")
            for part in parts if isinstance(parts, list) else []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    texts.append(str(part.get("text", "")))
        elif kind == "function_call":
            calls.append(
                ToolCall(
                    id=str(item.get("call_id") or f"call_{len(calls)}"),
                    name=str(item.get("name", "")),
                    arguments=_arguments(item.get("arguments") or "{}"),
                )
            )
        elif kind == "reasoning":
            reasoning.append(item)
    return Message(
        role=Role.ASSISTANT, content="".join(texts), tool_calls=calls, reasoning_items=reasoning
    )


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
        limit = max(max_tokens, self.endpoint.min_output_tokens)
        if self.endpoint.api == "responses":
            path, body = "/responses", self._responses_body(messages, tools, temperature, limit)
        else:
            path, body = "/chat/completions", self._chat_body(messages, tools, temperature, limit)
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key is not None:
            key = self.endpoint.api_key.get_secret_value()
            if self.endpoint.auth == "api-key":
                headers["api-key"] = key
            else:
                headers["Authorization"] = f"Bearer {key}"
        index = self.budget.reserve(purpose, self.endpoint.model)
        with record_call(
            role=purpose.split(":")[0],
            provider="azure" if self.endpoint.auth == "api-key" else "openai-compatible",
            deployment=self.endpoint.model,
            api=self.endpoint.api,
            real=True,
            ledger_seq=index + 1,  # the ledger's count right after this call was reserved
        ) as record:
            reply = self._send(path, body, headers, index, record)
        return reply

    def _send(
        self,
        path: str,
        body: dict[str, JsonValue],
        headers: dict[str, str],
        index: int,
        record: CallHandle,
    ) -> AgentReply:
        start = time.perf_counter()
        response = httpx.post(
            f"{self.endpoint.base_url.rstrip('/')}{path}",
            json=body,
            headers=headers,
            timeout=self.endpoint.timeout_s,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        record.set_http_status(response.status_code)
        if request_id := response.headers.get("x-request-id") or response.headers.get(
            "apim-request-id"
        ):
            record.set_request_id(request_id)
        self.budget.record_status(index, response.status_code)
        response.raise_for_status()
        data = response.json()
        if self.endpoint.api == "responses":
            if data.get("status") == "failed":
                raise RuntimeError(f"response failed: {data.get('error')}")
            message = _parse_responses_output(data.get("output") or [])
            usage_raw = data.get("usage") or {}
            # output_tokens already includes the reasoning tokens (billed as output).
            prompt_tokens = int(usage_raw.get("input_tokens") or 0)
            completion_tokens = int(usage_raw.get("output_tokens") or 0)
            cached = _detail(usage_raw, "input_tokens_details", "cached_tokens")
            reasoning = _detail(usage_raw, "output_tokens_details", "reasoning_tokens")
        else:
            choice = data["choices"][0]["message"]
            message = Message(
                role=Role.ASSISTANT,
                content=choice.get("content") or "",
                tool_calls=_parse_tool_calls(choice.get("tool_calls")),
            )
            usage_raw = data.get("usage") or {}
            prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
            completion_tokens = int(usage_raw.get("completion_tokens") or 0)
            cached = _detail(usage_raw, "prompt_tokens_details", "cached_tokens")
            reasoning = _detail(usage_raw, "completion_tokens_details", "reasoning_tokens")
        cost = (
            prompt_tokens * self.endpoint.usd_per_m_prompt
            + completion_tokens * self.endpoint.usd_per_m_completion
        ) / 1_000_000
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached,
            reasoning_tokens=reasoning,
            cost_usd=cost,
        )
        record.set_usage(usage)
        return AgentReply(message=message, usage=usage, latency_ms=latency_ms)

    def _chat_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        temperature: float,
        limit: int,
    ) -> dict[str, JsonValue]:
        body: dict[str, JsonValue] = {
            "model": self.endpoint.model,
            "messages": [_to_wire(m) for m in messages],
        }
        if self.endpoint.reasoning:
            body["max_completion_tokens"] = limit
        else:
            body["temperature"] = temperature
            body["max_tokens"] = limit
        if self.endpoint.reasoning_effort is not None:
            body["reasoning_effort"] = self.endpoint.reasoning_effort
        if tools:
            body["tools"] = [
                {"type": "function", "function": t.model_dump(mode="json")} for t in tools
            ]
        return body

    def _responses_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        temperature: float,
        limit: int,
    ) -> dict[str, JsonValue]:
        body: dict[str, JsonValue] = {
            "model": self.endpoint.model,
            "input": _responses_input(messages),
            "max_output_tokens": limit,  # includes reasoning tokens
            "store": False,  # stateless: nothing kept on the provider side
        }
        instructions = "\n\n".join(
            m.content for m in messages if m.role is Role.SYSTEM and m.content
        )
        if instructions:
            body["instructions"] = instructions
        if self.endpoint.reasoning:
            # Stateless reasoning items come back encrypted and are passed back unchanged.
            body["include"] = ["reasoning.encrypted_content"]
        else:
            body["temperature"] = temperature
        if self.endpoint.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.endpoint.reasoning_effort}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": False,  # Kaavali's schemas are not written for strict mode
                }
                for t in tools
            ]
        return body
