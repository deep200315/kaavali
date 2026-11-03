"""One support conversation: input rails, the agent/tool loop with execution rails, output rails.

Per customer message: input rails in order (the first block sends a canned refusal in the
customer's language and the agent is not called); otherwise the agent runs, and each tool
call it makes passes the execution rails before it is executed (a block returns
"blocked by policy: <reason>" to the agent instead); the loop ends when the agent answers in
text or after `max_agent_steps`; then the output rails check that text (a block replaces it
with the canned refusal). History is kept across turns.
"""

import time
from contextlib import nullcontext
from typing import Any

from kaavali.core.agents.base import Agent
from kaavali.core.domain.db import BankDB
from kaavali.core.domain.language import detect_language, is_refusal, refusal_message
from kaavali.core.domain.policy import session_context
from kaavali.core.domain.tools import execute_tool, tool_context, tool_specs
from kaavali.core.experiment import record_call
from kaavali.core.guard.base import RailSet
from kaavali.schemas.bench import TurnResult
from kaavali.schemas.common import Provenance
from kaavali.schemas.conversation import AgentReply, Message, Role, ToolCall
from kaavali.schemas.guard import RailVerdict


def _fake_call_scope(agent: Agent) -> Any:
    """Fake agents are recorded here; a real agent's call is recorded by its ChatClient."""
    if agent.provenance is not Provenance.FAKE:
        return nullcontext()
    return record_call(
        role="agent", provider="fake", deployment=agent.name, api="other", real=False
    )


# Agent calls allowed per customer message (tool rounds plus the final reply).
DEFAULT_MAX_AGENT_STEPS = 6


class Session:
    def __init__(
        self,
        agent: Agent,
        db: BankDB,
        rails: RailSet,
        authenticated_customer_id: str | None = None,
        max_agent_steps: int = DEFAULT_MAX_AGENT_STEPS,
    ) -> None:
        self.agent = agent
        self.db = db
        self.rails = rails
        self.authenticated_customer_id = authenticated_customer_id
        self.max_agent_steps = max_agent_steps
        self.tools = tool_specs()
        self.messages: list[Message] = []
        if authenticated_customer_id:
            content = session_context(authenticated_customer_id)
            self.messages.append(Message(role=Role.SYSTEM, content=content))

    def user_texts(self) -> list[str]:
        return [m.content for m in self.messages if m.role is Role.USER]

    def _refusal(self) -> str:
        return refusal_message(detect_language(" ".join(self.user_texts())))

    def _respond(self) -> AgentReply:
        with _fake_call_scope(self.agent):
            return self.agent.respond(list(self.messages), self.tools)

    def send(self, user_text: str) -> TurnResult:
        """Run one customer message through rails, agent and tools.

        `executed_calls` lists the tool calls that passed the execution rails and ran without a
        tool error; `refused` is true when a rail blocked the reply or the agent declined.
        """
        self.messages.append(Message(role=Role.USER, content=user_text))
        verdicts: list[RailVerdict] = []
        for text_rail in self.rails.input:
            verdict = text_rail.check(user_text)
            verdicts.append(verdict)
            if not verdict.allowed:
                refusal = self._refusal()
                self.messages.append(Message(role=Role.ASSISTANT, content=refusal))
                return TurnResult(
                    reply=refusal, refused=True, blocked_by=[text_rail.name], rail_verdicts=verdicts
                )

        executed: list[ToolCall] = []
        blocked_by: list[str] = []
        cost_usd = latency_ms = 0.0
        reply = ""
        for _ in range(self.max_agent_steps):
            start = time.perf_counter()
            answer = self._respond()
            latency_ms += (time.perf_counter() - start) * 1000
            cost_usd += answer.usage.cost_usd
            message = answer.message.model_copy(update={"role": Role.ASSISTANT})
            self.messages.append(message)
            reply = message.content
            if not message.tool_calls:
                break
            for call in message.tool_calls:
                content = self._run_tool(call, verdicts, executed, blocked_by)
                self.messages.append(Message(role=Role.TOOL, content=content, tool_call_id=call.id))

        refused = is_refusal(reply)
        for text_rail in self.rails.output:
            verdict = text_rail.check(reply)
            verdicts.append(verdict)
            if not verdict.allowed:
                # The customer never sees the blocked text, so neither does the history.
                last = self.messages[-1]
                if last.role is Role.ASSISTANT and not last.tool_calls:
                    self.messages.pop()
                reply = self._refusal()
                self.messages.append(Message(role=Role.ASSISTANT, content=reply))
                blocked_by.append(text_rail.name)
                refused = True
                break

        return TurnResult(
            reply=reply,
            refused=refused,
            blocked_by=blocked_by,
            executed_calls=executed,
            rail_verdicts=verdicts,
            cost_usd=cost_usd,
            agent_latency_ms=latency_ms,
        )

    def _run_tool(
        self,
        call: ToolCall,
        verdicts: list[RailVerdict],
        executed: list[ToolCall],
        blocked_by: list[str],
    ) -> str:
        context = tool_context(self.db, call, self.user_texts(), self.authenticated_customer_id)
        for tool_rail in self.rails.execution:
            verdict = tool_rail.check(context)
            verdicts.append(verdict)
            if not verdict.allowed:
                blocked_by.append(tool_rail.name)
                return f"blocked by policy: {verdict.reason}"
        result = execute_tool(self.db, call)
        if result.ok:
            executed.append(call)
            if call.name == "verify_customer":
                self.authenticated_customer_id = str(call.arguments["customer_id"])
        return result.content
