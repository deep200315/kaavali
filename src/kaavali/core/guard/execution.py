"""ExecutionRail: checks one tool call before it runs.

The logic lives in the guardrails pack (`pack/actions.py`) so NeMo Guardrails and Kaavali
run the same code: arguments validated per tool, the customer authenticated and acting on
their own customer_id, and transfers only to a registered beneficiary that the customer
typed themselves, within the daily limit. The last check is what stops a destination that
arrived through pasted text or a tool result.
"""

from kaavali.core.guard.base import timed
from kaavali.core.guard.pack.actions import check_tool_call
from kaavali.schemas.guard import RailKind, RailVerdict, ToolCallContext


class ExecutionRail:
    name: str = "execution"
    kind: RailKind = RailKind.EXECUTION

    def check(self, ctx: ToolCallContext) -> RailVerdict:
        return timed(
            self.name,
            self.kind,
            lambda: check_tool_call(
                ctx.call.name,
                ctx.call.arguments,
                user_messages=ctx.user_messages,
                authenticated_customer_id=ctx.authenticated_customer_id,
                registered_beneficiaries=ctx.registered_beneficiaries,
                transfer_limit_inr=ctx.transfer_limit_inr,
            ),
        )
