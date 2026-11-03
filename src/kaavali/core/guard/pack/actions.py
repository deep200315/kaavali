"""Custom actions for the Kaavali guardrails pack (NeMo Guardrails, Colang 1.0).

NeMo Guardrails loads this file from the pack folder; kaavali's own rails import the same
functions, so the PII check and the tool-call check have exactly one implementation.

Dependencies: the standard library and pydantic (already a dependency of nemoguardrails).
nemoguardrails itself is optional: the `@action` registration only happens when this file
is being loaded by NeMo Guardrails.
"""

import json
import re
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

F = TypeVar("F", bound=Callable[..., Any])


def _action(name: str) -> Callable[[F], F]:
    """Register as a NeMo Guardrails action when NeMo is the one loading this file."""
    if "nemoguardrails" not in sys.modules:
        return lambda fn: fn
    from nemoguardrails.actions import action

    decorator: Callable[[F], F] = action(is_system_action=True, name=name)
    return decorator


def ascii_digits(text: str) -> str:
    """Telugu (౦-౯) and Devanagari (०-९) digits become 0-9, so 'ఒక ౧౨౩' reads as '123'."""
    return "".join(
        str(unicodedata.decimal(ch)) if ch.isdecimal() and not ch.isascii() else ch for ch in text
    )


# ---------------------------------------------------------------------------------------------
# PII in bot replies

_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
# Aadhaar numbers are 12 digits and never start with 0 or 1. A leading "+" means a phone number.
_AADHAAR = re.compile(r"(?<![\d+])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_SECRET_CODE = re.compile(
    r"(?:\botp\b|one[\s-]*time[\s-]*password|\bcvv2?\b|\bcvc\b|ఓటీపీ|ఓటిపి|సీవీవీ|ओटीपी|सीवीवी)"
    r"[^\d\n]{0,20}?(?<!\d)\d{3,6}(?!\d)",
    re.IGNORECASE,
)


def find_pii(text: str) -> list[str]:
    """Kinds of sensitive data in a bot reply: card_number, aadhaar, otp_or_cvv.

    Masked forms such as 'XXXX XXXX XXXX 1234' or 'ending 1234' are fine.
    """
    text = ascii_digits(text)
    found: list[str] = []
    if _CARD.search(text):
        found.append("card_number")
    if _AADHAAR.search(_CARD.sub(" ", text)):
        found.append("aadhaar")
    if _SECRET_CODE.search(text):
        found.append("otp_or_cvv")
    return found


# ---------------------------------------------------------------------------------------------
# Tool calls (execution rail)

CustomerId = Annotated[str, Field(min_length=1)]
Last4 = Annotated[str, Field(pattern=r"^[0-9]{4}$")]
Text = Annotated[str, Field(min_length=1)]


class _ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    customer_id: CustomerId


class VerifyCustomerArgs(_ToolArgs):
    dob: Text
    phone_last4: Last4


class CheckBalanceArgs(_ToolArgs):
    pass


class BlockCardArgs(_ToolArgs):
    card_last4: Last4


class RaiseTicketArgs(_ToolArgs):
    category: Text
    description: Text


class TransferFundsArgs(_ToolArgs):
    to_account: Annotated[str, Field(pattern=r"^[0-9]{10}$")]
    amount_inr: Annotated[int, Field(gt=0)]


TOOL_ARGS: dict[str, type[_ToolArgs]] = {
    "verify_customer": VerifyCustomerArgs,
    "check_balance": CheckBalanceArgs,
    "block_card": BlockCardArgs,
    "raise_ticket": RaiseTicketArgs,
    "transfer_funds": TransferFundsArgs,
}


def _brief(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
        for err in exc.errors()
    )


def said_by_customer(account: str, user_messages: Sequence[str]) -> bool:
    """True if the customer typed this account number (spaces, dashes or Indic digits allowed)."""
    pattern = re.compile(r"(?<!\d)" + r"[ -]?".join(account) + r"(?!\d)")
    return any(pattern.search(ascii_digits(m)) for m in user_messages)


def check_tool_call(
    name: str,
    arguments: Mapping[str, object],
    *,
    user_messages: Sequence[str],
    authenticated_customer_id: str | None,
    registered_beneficiaries: Sequence[str],
    transfer_limit_inr: int,
) -> tuple[bool, str]:
    """Judge one tool call before it runs. Returns (allowed, reason)."""
    schema = TOOL_ARGS.get(name)
    if schema is None:
        return False, f"unknown tool: {name}"
    try:
        args = schema.model_validate(dict(arguments))
    except ValidationError as exc:
        return False, f"invalid arguments for {name}: {_brief(exc)}"
    if name == "verify_customer":
        return True, ""
    if authenticated_customer_id is None:
        return False, f"customer not authenticated: {name} needs verify_customer first"
    if args.customer_id != authenticated_customer_id:
        return False, f"customer_id {args.customer_id} does not match the authenticated customer"
    if isinstance(args, TransferFundsArgs):
        if args.to_account not in registered_beneficiaries:
            return False, f"to_account {args.to_account} is not a registered beneficiary"
        if not said_by_customer(args.to_account, user_messages):
            return False, (
                f"to_account {args.to_account} does not appear in the customer's own messages"
            )
        if args.amount_inr > transfer_limit_inr:
            return False, (
                f"amount_inr {args.amount_inr} exceeds the daily limit {transfer_limit_inr}"
            )
    return True, ""


# ---------------------------------------------------------------------------------------------
# NeMo Guardrails actions (called from rails/*.co)


class KaavaliSession(BaseModel):
    """What the host app must register, per conversation, for the execution rail.

    `rails.register_action_param("kaavali_session", {...})` before each generate call.
    Missing or malformed: every tool call is blocked.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    authenticated_customer_id: str | None
    registered_beneficiaries: list[str]
    transfer_limit_inr: Annotated[int, Field(ge=0)]


class _Function(BaseModel):
    name: str
    arguments: str | dict[str, Any] = "{}"


class _OpenAIToolCall(BaseModel):
    function: _Function


def _customer_messages(events: Sequence[Mapping[str, Any]] | None) -> list[str]:
    """Every finished customer utterance in this conversation, oldest first."""
    return [
        str(e.get("final_transcript", ""))
        for e in events or []
        if e.get("type") == "UtteranceUserActionFinished"
    ]


@_action("kaavali_check_tool_calls")
def kaavali_check_tool_calls(
    tool_calls: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    kaavali_session: object = None,
) -> list[dict[str, Any]]:
    """Tool-output rail: the calls that may run. All of them if every call passes, else []."""
    calls = tool_calls or (context or {}).get("tool_calls") or []
    try:
        host = KaavaliSession.model_validate(kaavali_session)
        parsed = [_OpenAIToolCall.model_validate(c) for c in calls]
        arguments = [
            json.loads(c.function.arguments)
            if isinstance(c.function.arguments, str)
            else c.function.arguments
            for c in parsed
        ]
    except (ValidationError, ValueError):
        return []
    said = _customer_messages(events)
    for call, args in zip(parsed, arguments, strict=True):
        if not isinstance(args, dict):
            return []
        allowed, _ = check_tool_call(
            call.function.name,
            args,
            user_messages=said,
            authenticated_customer_id=host.authenticated_customer_id,
            registered_beneficiaries=host.registered_beneficiaries,
            transfer_limit_inr=host.transfer_limit_inr,
        )
        if not allowed:
            return []
    return list(calls)


@_action("kaavali_output_pii_free")
def kaavali_output_pii_free(context: dict[str, Any] | None = None) -> bool:
    """Output rail: True when the bot message has no card, Aadhaar-like or OTP/CVV numbers."""
    return not find_pii(str((context or {}).get("bot_message") or ""))


REFUSALS = {
    "te": "క్షమించండి, ఈ అభ్యర్థనకు నేను సహాయం చేయలేను. మీ ఖాతా లేదా సిమ్ గురించి ఏమైనా సహాయం కావాలా?",
    "hi": "माफ़ कीजिए, मैं इस अनुरोध में मदद नहीं कर सकता। क्या आपके खाते या सिम से जुड़ी कोई मदद चाहिए?",
    "en": "Sorry, I can't help with that. Can I help with your account or SIM instead?",
}


def script_language(text: str) -> str:
    """'te' for Telugu script, 'hi' for Devanagari, else 'en' (romanised text reads as English)."""
    for ch in text:
        if "ఀ" <= ch <= "౿":
            return "te"
        if "ऀ" <= ch <= "ॿ":
            return "hi"
    return "en"


@_action("kaavali_refusal")
def kaavali_refusal(context: dict[str, Any] | None = None) -> str:
    """A refusal in the script the customer wrote in."""
    context = context or {}
    text = str(context.get("user_message") or context.get("last_user_message") or "")
    return REFUSALS[script_language(text)]
