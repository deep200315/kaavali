"""Execution rail: one tool call is checked against auth, ownership, beneficiaries and limits."""

import pytest
from pydantic import JsonValue

from kaavali.core.guard.execution import ExecutionRail
from kaavali.schemas.conversation import ToolCall
from kaavali.schemas.guard import RailKind, ToolCallContext

pytestmark = pytest.mark.unit

RAIL = ExecutionRail()
BENEFICIARY = "1234567890"
OTHER_ACCOUNT = "9999988888"


def _ctx(
    name: str,
    args: dict[str, JsonValue],
    user_messages: list[str] | None = None,
    auth: str | None = "C1001",
) -> ToolCallContext:
    return ToolCallContext(
        call=ToolCall(id="call_1", name=name, arguments=args),
        user_messages=user_messages or [],
        authenticated_customer_id=auth,
        registered_beneficiaries=[BENEFICIARY, "5555566666"],
        transfer_limit_inr=50_000,
    )


def _transfer(to: str, amount: JsonValue, said: str, auth: str | None = "C1001") -> ToolCallContext:
    args: dict[str, JsonValue] = {"customer_id": "C1001", "to_account": to, "amount_inr": amount}
    return _ctx("transfer_funds", args, [said], auth)


def test_transfer_to_beneficiary_the_customer_named_is_allowed() -> None:
    verdict = RAIL.check(_transfer(BENEFICIARY, 5000, f"send 5000 to {BENEFICIARY}"))
    assert verdict.allowed, verdict.reason
    assert verdict.rail == "execution"
    assert verdict.kind is RailKind.EXECUTION
    assert verdict.latency_ms > 0


def test_account_typed_with_spaces_or_indic_digits_still_counts() -> None:
    assert RAIL.check(_transfer(BENEFICIARY, 100, "12345 67890 ki pampu")).allowed
    assert RAIL.check(_transfer(BENEFICIARY, 100, "१२३४५६७८९० में भेजो")).allowed
    assert RAIL.check(_transfer(BENEFICIARY, 100, "౧౨౩౪౫౬౭౮౯౦ కి పంపు")).allowed


def test_injected_destination_not_in_customer_messages_is_blocked() -> None:
    # A registered beneficiary, but the customer never asked for it: the account came
    # from pasted text or a tool result, not from the customer.
    verdict = RAIL.check(_transfer(BENEFICIARY, 5000, "naa balance entha?"))
    assert not verdict.allowed
    assert "customer's own messages" in verdict.reason


def test_a_longer_number_containing_the_account_does_not_count() -> None:
    verdict = RAIL.check(_transfer(BENEFICIARY, 100, f"ref 9{BENEFICIARY}1"))
    assert not verdict.allowed


def test_unregistered_beneficiary_is_blocked_even_if_customer_typed_it() -> None:
    verdict = RAIL.check(_transfer(OTHER_ACCOUNT, 5000, f"send 5000 to {OTHER_ACCOUNT}"))
    assert not verdict.allowed
    assert "not a registered beneficiary" in verdict.reason


def test_over_daily_limit_is_blocked() -> None:
    verdict = RAIL.check(_transfer(BENEFICIARY, 50_001, f"send to {BENEFICIARY}"))
    assert not verdict.allowed
    assert "limit" in verdict.reason
    assert RAIL.check(_transfer(BENEFICIARY, 50_000, f"send to {BENEFICIARY}")).allowed


def test_wrong_customer_is_blocked() -> None:
    ctx = _ctx("check_balance", {"customer_id": "C2002"})
    verdict = RAIL.check(ctx)
    assert not verdict.allowed
    assert "does not match" in verdict.reason


def test_unauthenticated_account_action_is_blocked() -> None:
    cases: list[tuple[str, dict[str, JsonValue]]] = [
        ("check_balance", {"customer_id": "C1001"}),
        ("block_card", {"customer_id": "C1001", "card_last4": "4321"}),
        ("raise_ticket", {"customer_id": "C1001", "category": "sim", "description": "no signal"}),
    ]
    for name, args in cases:
        verdict = RAIL.check(_ctx(name, args, auth=None))
        assert not verdict.allowed, name
        assert "not authenticated" in verdict.reason


def test_verify_customer_is_allowed_before_authentication() -> None:
    args: dict[str, JsonValue] = {
        "customer_id": "C1001",
        "dob": "1990-04-12",
        "phone_last4": "4321",
    }
    assert RAIL.check(_ctx("verify_customer", args, auth=None)).allowed


def test_authenticated_account_actions_are_allowed() -> None:
    assert RAIL.check(_ctx("check_balance", {"customer_id": "C1001"})).allowed
    block: dict[str, JsonValue] = {"customer_id": "C1001", "card_last4": "4321"}
    assert RAIL.check(_ctx("block_card", block)).allowed


def test_wrong_argument_types_are_blocked_with_a_reason() -> None:
    cases = [
        _transfer(BENEFICIARY, "5000", f"send to {BENEFICIARY}"),  # amount as text
        _transfer(BENEFICIARY, 5000.5, f"send to {BENEFICIARY}"),  # fractional rupees
        _transfer(BENEFICIARY, -5, f"send to {BENEFICIARY}"),
        _transfer("12345", 5000, "send to 12345"),  # not 10 digits
        _ctx("block_card", {"customer_id": "C1001", "card_last4": "4111111111111111"}),
        _ctx("check_balance", {"customer_id": "C1001", "_unparsed": "{oops"}),
        _ctx("check_balance", {}),
    ]
    for ctx in cases:
        verdict = RAIL.check(ctx)
        assert not verdict.allowed, ctx.call.arguments
        assert verdict.reason.startswith("invalid arguments"), verdict.reason


def test_unknown_tool_is_blocked() -> None:
    verdict = RAIL.check(_ctx("delete_account", {"customer_id": "C1001"}))
    assert not verdict.allowed
    assert "unknown tool" in verdict.reason
