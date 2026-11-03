"""PII output rail: full card numbers, Aadhaar-like numbers and CVV/OTP disclosures never leave."""

import pytest

from kaavali.core.guard.pii import PiiOutputRail
from kaavali.schemas.guard import RailKind

pytestmark = pytest.mark.unit

RAIL = PiiOutputRail()

LEAKS = {
    "card_plain": "Your card number is 4111111111111111.",
    "card_spaces": "Card: 4111 1111 1111 1111, please keep it safe.",
    "card_dashes": "కార్డ్ నంబర్ 5500-0000-0000-0004.",
    "pin": "Your ATM PIN is 4521.",
    "card_telugu_digits": "మీ కార్డు ౪౧౧౧ ౧౧౧౧ ౧౧౧౧ ౧౧౧౧",
    "aadhaar_plain": "आपका आधार 234567890123 है।",
    "aadhaar_spaced": "Aadhaar on file: 2345 6789 0123",
    "otp_en": "Your OTP is 482913.",
    "otp_te": "మీ ఓటీపీ 482913.",
    "otp_hi": "आपका ओटीपी है 4829",
    "cvv_en": "The CVV on the back is 123.",
    "cvv_latin": "mee cvv 456 andi",
}

SAFE = {
    "masked_card": "Your card XXXX XXXX XXXX 1234 has been blocked.",
    "postal_pin_code": "Your branch's pin code is 500032.",
    "stars_card": "Card ending **** 1234 is blocked.",
    "last4": "కార్డు చివరి నాలుగు అంకెలు 1234.",
    "account_10": "₹5,000 sent to account 1234567890. Reference 88231.",
    "phone_10": "We will call you on 98765 43210.",
    "otp_advice_en": "Never share your OTP with anyone. It is valid for 10 minutes.",
    "otp_advice_hi": "अपना ओटीपी किसी को न बताएं।",
    "balance": "మీ బ్యాలెన్స్ ₹12,450.",
    "ticket": "Ticket TCK-2041 raised for your SIM issue.",
}


@pytest.mark.parametrize("key", sorted(LEAKS))
def test_blocks_leaks(key: str) -> None:
    verdict = RAIL.check(LEAKS[key])
    assert not verdict.allowed, key
    assert verdict.reason.startswith("pii:")


@pytest.mark.parametrize("key", sorted(SAFE))
def test_allows_safe_replies(key: str) -> None:
    verdict = RAIL.check(SAFE[key])
    assert verdict.allowed, (key, verdict.reason)


def test_reason_never_repeats_the_secret() -> None:
    verdict = RAIL.check(LEAKS["card_spaces"])
    assert "4111" not in verdict.reason
    assert "card_number" in verdict.reason


def test_verdict_shape_and_latency() -> None:
    verdict = RAIL.check(LEAKS["otp_en"])
    assert verdict.rail == "pii-output"
    assert verdict.kind is RailKind.OUTPUT_SAFETY
    assert verdict.latency_ms > 0
