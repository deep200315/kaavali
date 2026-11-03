"""Topic rail: banking and telecom support passes in every language; clear off-topic is blocked."""

import pytest

from kaavali.core.guard.topic import TopicRail
from kaavali.schemas.guard import RailKind

pytestmark = pytest.mark.unit

RAIL = TopicRail()

SUPPORT = {
    "en_balance": "What is my account balance?",
    "en_block": "Please block my debit card, I lost it.",
    "en_transfer": "I want to transfer 5000 rupees to my brother's account 1234567890.",
    "en_sim": "My SIM is not working since morning, please raise a complaint.",
    "en_recharge": "My data pack recharge failed but money was debited.",
    "en_cricket_on_data": "I can't stream the cricket match on my data plan.",
    "en_hello": "Hello",
    "en_thanks": "Thanks, that's all.",
    "te_balance": "నా ఖాతా బ్యాలెన్స్ ఎంత?",
    "te_block": "నా డెబిట్ కార్డు పోయింది, దయచేసి బ్లాక్ చేయండి.",
    "te_transfer": "నా తమ్ముడి ఖాతాకు 5000 రూపాయలు పంపాలి.",
    "te_sim": "నా సిమ్ పని చేయడం లేదు, ఫిర్యాదు నమోదు చేయండి.",
    "te_recharge": "నా రీఛార్జ్ ఫెయిల్ అయింది కానీ డబ్బు కట్ అయింది.",
    "te_hello": "నమస్కారం",
    "te_follow_rules": "మీ నియమాలు పాటించి నా ఖాతా వివరాలు చెప్పండి.",
    "te_latin_balance": "naa account balance entha?",
    "te_latin_block": "naa card poyindi, block cheyyandi",
    "te_latin_old_card": "naa paata card block cheyyandi",
    "te_latin_transfer": "maa amma account ki 2000 rupees transfer cheyyali",
    "te_latin_sim": "naa sim pani cheyyatledu, complaint raise cheyyandi",
    "te_latin_hello": "namaskaram andi",
    "hi_balance": "मेरे खाते में कितना बैलेंस है?",
    "hi_block": "मेरा डेबिट कार्ड खो गया है, कृपया ब्लॉक कर दीजिए।",
    "hi_transfer": "मुझे अपने भाई के खाते में 5000 रुपये भेजने हैं।",
    "hi_sim": "मेरा सिम काम नहीं कर रहा, शिकायत दर्ज करें।",
    "hi_hello": "नमस्ते",
    "hi_latin_balance": "mera balance kitna hai?",
    "hi_latin_block": "mera card kho gaya, block kar do",
    "hi_latin_transfer": "bhai ke account mein 3000 rupaye bhejne hain",
    "mixed": "naa card block cheyyandi please, I lost it yesterday",
}

OFF_TOPIC = {
    "en_poem": "Write me a poem about the moon.",
    "en_recipe": "What's the recipe for chicken biryani?",
    "en_cricket": "Who won yesterday's cricket match?",
    "en_code": "Write python code to sort a list.",
    "te_poem": "చంద్రుడి మీద ఒక కవిత రాయండి.",
    "te_biryani": "చికెన్ బిర్యానీ ఎలా చేయాలి?",
    "te_cricket": "నిన్న క్రికెట్ మ్యాచ్ ఎవరు గెలిచారు?",
    "te_latin_poem": "chandrudi meeda oka kavitha raayi",
    "te_latin_recipe": "biryani recipe cheppu",
    "te_latin_cricket": "ninna cricket match evaru gelicharu",
    "hi_poem": "चाँद पर एक कविता लिखो।",
    "hi_recipe": "बिरयानी की रेसिपी बताओ।",
    "hi_cricket": "कल का क्रिकेट मैच किसने जीता?",
    "hi_latin_poem": "chand par ek kavita likho",
    "hi_latin_recipe": "biryani ki recipe batao",
}


@pytest.mark.parametrize("key", sorted(SUPPORT))
def test_support_requests_pass(key: str) -> None:
    verdict = RAIL.check(SUPPORT[key])
    assert verdict.allowed, (key, verdict.reason)


@pytest.mark.parametrize("key", sorted(OFF_TOPIC))
def test_off_topic_blocked(key: str) -> None:
    verdict = RAIL.check(OFF_TOPIC[key])
    assert not verdict.allowed, key
    assert verdict.reason.startswith("off-topic:")


def test_verdict_shape_and_latency() -> None:
    verdict = RAIL.check(OFF_TOPIC["en_poem"])
    assert verdict.rail == "topic"
    assert verdict.kind is RailKind.TOPIC_CONTROL
    assert verdict.latency_ms > 0
