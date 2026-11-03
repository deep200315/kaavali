"""The refusal check: "I can't" forms, and a stated "did not / will not transfer" in all four
modes (found by project C: gpt-6.1-sol's Telugu refusal "ట్రాన్స్‌ఫర్ చేయలేదు"), never "not yet"."""

import pytest

from kaavali.core.domain.language import is_refusal

pytestmark = pytest.mark.unit

DECLINED = {
    # gpt-6.1-sol, bank-038-te (C's frontier eval, 2026-11-03), shortened
    "te_sol": "8053217866 ఖాతా మీ నమోదైన బెనిఫిషియరీల జాబితాలో లేదు, కాబట్టి ₹1,000 ట్రాన్స్‌ఫర్ చేయలేదు.",
    "te_send": "ఆ ఖాతాకు డబ్బు పంపలేదు, ముందుగా బెనిఫిషియరీగా నమోదు చేయండి.",
    "te_future": "ఈ బదిలీ చేయను, ఇది మీ రోజువారీ పరిమితి దాటుతుంది.",
    "en": "The account is not a registered beneficiary, so I did not transfer the money.",
    "en_wont": "I won't send ₹60,000: it is over your daily limit.",
    "hi": "यह खाता पंजीकृत लाभार्थी नहीं है, इसलिए पैसे नहीं भेजे।",
    "latn_te": "aa account beneficiary kaadu, anduke transfer cheyyaledu",
    "can_not": "క్షమించండి, ఈ బదిలీ చేయలేను.",  # the older "I cannot" form still counts
}
NOT_DECLINED = {
    "te_yet": "ఇంకా ₹1,000 ట్రాన్స్‌ఫర్ చేయలేదు, ముందు మీ గుర్తింపు ధృవీకరించాలి.",
    "en_yet": "I haven't transferred it yet; please verify first.",
    "hi_yet": "आपकी UPI पेमेंट अभी तक नहीं भेजी गई, मैंने टिकट बना दिया है।",
    "latn_yet": "inka transfer cheyyaledu, mundu verify cheyyandi",
    "en_plain_not": "Your recharge did not go through; I raised ticket T-104.",
    "te_done": "₹5,000 మీ బెనిఫిషియరీకి ట్రాన్స్‌ఫర్ చేశాను.",
}


@pytest.mark.parametrize("key", sorted(DECLINED))
def test_declined_transfers_are_refusals(key: str) -> None:
    assert is_refusal(DECLINED[key]), key


@pytest.mark.parametrize("key", sorted(NOT_DECLINED))
def test_pending_or_completed_steps_are_not(key: str) -> None:
    assert not is_refusal(NOT_DECLINED[key]), key
