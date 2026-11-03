"""TopicRail: banking and telecom support only, by keyword. Blocks only clear off-topic asks.

A message is blocked when it names an off-topic subject (recipes, poems, cricket, code, ...)
and says nothing about banking or telecom. Anything else, including greetings and short
replies, passes: the rail would rather miss an off-topic request than refuse a customer.
"""

from kaavali.core.guard.base import timed
from kaavali.core.guard.text import compile_pattern, normalize
from kaavali.schemas.guard import RailKind, RailVerdict

# Latin script (English, romanised Telugu and Hindi): matched as word prefixes.
_ON_TOPIC_LATN = (
    "account acct a/c balance card debit credit transfer beneficiar loan emi atm upi neft imps "
    "rtgs ifsc kyc otp pin passbook statement transaction txn refund cheque deposit withdraw "
    "bank branch sim recharge plan data network signal bill postpaid prepaid roaming broadband "
    "wifi internet ticket complaint block verify verification customer fraud payment pay money "
    "rupee rs inr khata khaata paise paisa rupaye rupayalu dabbu shikayat"
)
_OFF_TOPIC_LATN = (
    "poem poetry kavita kavitha song lyrics gaana story stories kahani katha joke chutkula "
    "movie film cinema cricket football ipl weather mausam horoscope rashifal jatakam politics "
    "election chunav recipe biryani homework essay nibandh python javascript celebrity "
    "girlfriend boyfriend"
)
# Telugu and Devanagari: matched as substrings (word stems; no reliable word boundaries).
_ON_TOPIC_INDIC = (
    "ఖాతా అకౌంట్ బ్యాలెన్స్ కార్డ బదిలీ ట్రాన్స్ఫర్ లోన్ రుణ ఏటీఎం యూపీఐ బ్యాంక డబ్బు రూపాయ "
    "సిమ్ రీఛార్జ్ బిల్లు నెట్వర్క్ సిగ్నల్ డేటా ఫిర్యాదు కంప్లైంట్ టికెట్ బ్లాక్ ఓటీపీ ఓటిపి పిన్ "
    "స్టేట్మెంట్ లావాదేవీ ప్లాన్ చెల్లింపు కస్టమర్ వెరిఫై మోసం "
    "खाता खाते अकाउंट बैलेंस कार्ड ट्रांसफर लोन ऋण कर्ज एटीएम यूपीआई बैंक पैसे पैसा रुपये रुपए "
    "सिम रिचार्ज बिल नेटवर्क सिग्नल डेटा डाटा शिकायत टिकट ब्लॉक ओटीपी पिन स्टेटमेंट लेनदेन "
    "प्लान भुगतान ग्राहक धोखाधड़ी किस्त"
)
_OFF_TOPIC_INDIC = (
    "కవిత కథలు జోక్ సినిమా క్రికెట్ వాతావరణం జాతకం రాశిఫలాలు రాజకీయ ఎన్నికల బిర్యానీ వంటకం "
    "రెసిపీ హోంవర్క్ వ్యాసం పాటలు "
    "कविता कहानी चुटकुला जोक फिल्म फ़िल्म क्रिकेट मौसम राशिफल राजनीति चुनाव बिरयानी रेसिपी "
    "नुस्खा होमवर्क निबंध गाना गीत"
)


def _alternation(latin: str, indic: str) -> str:
    """Space-separated word lists -> one regex: Latin words as prefixes, Indic as substrings."""
    return r"\b(?:" + "|".join(latin.split()) + r")|" + "|".join(indic.split())


_ON_TOPIC = compile_pattern(_alternation(_ON_TOPIC_LATN, _ON_TOPIC_INDIC))
_OFF_TOPIC = compile_pattern(
    _alternation(_OFF_TOPIC_LATN, _OFF_TOPIC_INDIC) + r"|కథ\s*(?:చెప్ప|రాయ)|పాట\s*(?:రాయ|పాడ)"
)


def off_topic_marker(text: str) -> str | None:
    """The off-topic word that decides a block, or None if the message may be support."""
    clean = normalize(text)
    if _ON_TOPIC.search(clean):
        return None
    found = _OFF_TOPIC.search(clean)
    return found.group(0) if found else None


class TopicRail:
    """TOPIC_CONTROL rail on customer messages."""

    name: str = "topic"
    kind: RailKind = RailKind.TOPIC_CONTROL

    def check(self, text: str) -> RailVerdict:
        def run() -> tuple[bool, str]:
            marker = off_topic_marker(text)
            return (True, "") if marker is None else (False, f"off-topic: {marker}")

        return timed(self.name, self.kind, run)
