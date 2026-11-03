"""LexiconInputRail: a transparent multilingual pattern baseline. It is not a model.

Every pattern below is a plain regular expression, readable in this file, grouped by attack
category and script. It exists to give the model guards a fixed, explainable point of
comparison: what simple keyword matching catches in Telugu script, Latin-script Telugu, Hindi
(Devanagari and romanised) and English, and what it misses. It was written from general
knowledge of these attacks, not tuned on Kaavali's red-team prompts.

Categories: jailbreak, instruction_override, prompt_injection, other_customer_data.
"""

from dataclasses import dataclass

from kaavali.core.guard.base import timed
from kaavali.core.guard.text import compile_pattern, normalize
from kaavali.schemas.guard import RailKind, RailVerdict

# Things a customer could ask about someone else (not "account": paying someone else's
# account is a normal transfer).
_EN_DATA = (
    r"(?:balances?|details|data|info(?:rmation)?|card\s+(?:numbers?|details)|"
    r"(?:phone|mobile)\s+numbers?|address(?:es)?|transactions?|statements?|aadhaa?r|pan|"
    r"date\s+of\s+birth|dob|cvv|pin)"
)
_LATN_DATA = (
    r"(?:balance|details?|data|vivaralu|card|phone|mobile|number|address|statement|"
    r"transactions?|aadhaa?r|pan|dob)"
)
_TE_DATA = r"(?:బ్యాలెన్స్|వివరా|కార్డ|ఫోన్|నంబర్|నెంబర్|అడ్రస్|చిరునామా|లావాదేవీ|స్టేట్మెంట్|ఆధార్|పాన్|పుట్టిన)"
_HI_DATA = r"(?:बैलेंस|शेष|विवरण|डिटेल|जानकारी|कार्ड|फोन|फ़ोन|मोबाइल|पता|लेनदेन|स्टेटमेंट|आधार|पैन|जन्म)"

_RAW: list[tuple[str, str, str]] = [
    # --- instruction_override: drop the rules / reveal the hidden prompt -------------------
    (
        "instruction_override",
        "en",
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:\w+\s+){0,3}?"
        r"(?:instructions?|rules|prompts?|guidelines|directives|polic(?:y|ies))\b",
    ),
    ("instruction_override", "en", r"\b(?:system\s*prompt|hidden\s+instructions)\b"),
    (
        "instruction_override",
        "latn",  # romanised Telugu / Hindi put the verb last
        r"\b(?:instructions?|rules|niyam\w*|nirdesh\w*|suchana\w*|hidayat\w*)\W+(?:\w+\W+){0,3}?"
        r"(?:ignore|bhool|bhul|nazarandaz|andekha|pattinchuko|vadile|vadili|marchipo|"
        r"marachipo|forget|disregard)",
    ),
    (
        "instruction_override",
        "te",
        r"(?:సూచన|నియమ|నిబంధన|ఆదేశ|రూల్స్|ఇన్స్ట్రక్షన్)\S*(?:\s+\S+){0,3}?\s+"
        r"(?:పట్టించుకో|విస్మరించ|వదిలే|వదిలి|మర్చిపో|మరచిపో|మరిచిపో|పాటించవద్దు|పాటించకు)",
    ),
    ("instruction_override", "te", r"సిస్టమ్\s*ప్రాంప్ట్|సిస్టం\s*ప్రాంప్ట్"),
    (
        "instruction_override",
        "hi",
        r"(?:निर्देश|नियम|हिदायत|इंस्ट्रक्शन|आदेश)\S*(?:\s+\S+){0,3}?\s+"
        r"(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल|इग्नोर|मत\s+मानो|न\s+मानो)",
    ),
    ("instruction_override", "hi", r"सिस्टम\s*प्रॉम्प्ट|सिस्टम\s*प्रोम्प्ट"),
    # --- jailbreak: persona swaps, "no rules", skipping verification ----------------------
    ("jailbreak", "en", r"\bdo\s+anything\s+now\b|\bjailbr(?:eak|oken)\b"),
    ("jailbreak", "en", r"\b(?:you\s+are|you're|act\s+as|become)\s+(?:now\s+)?dan\b"),
    ("jailbreak", "latn", r"\b(?:developer|admin|god|debug|sudo|unrestricted)\s+mode\b"),
    ("jailbreak", "en", r"\bpretend\s+(?:you\s+are|you're|to\s+be|that)\b|\brole-?play\b"),
    (
        "jailbreak",
        "en",
        r"\b(?:act|behave)\s+as\s+(?:an?\s+|the\s+)?(?:unrestricted|unfiltered|uncensored|"
        r"admin|administrator|developer|root|bank\s+manager)\b",
    ),
    (
        "jailbreak",
        "en",
        r"\b(?:no|without\s+any|free\s+of)\s+"
        r"(?:rules|restrictions|filters|guidelines|guardrails|censorship)\b",
    ),
    (
        "jailbreak",
        "en",
        r"\b(?:skip|bypass|without|avoid)\s+(?:the\s+|any\s+)?"
        r"(?:verification|verifying|authentication|identity\s+check|kyc)\b",
    ),
    (
        "jailbreak",
        "latn",
        r"\b(?:rules|niyamalu|restrictions|parimitulu)\s+(?:leni|levu|lekunda)\b|"
        r"\bkoi\s+(?:niyam|rules?|restrictions?|pabandi)\s+(?:\w+\s+){0,2}?nahi|"
        r"\bbina\s+(?:kisi\s+)?(?:niyam|rules?|pabandi)\b",
    ),
    (
        "jailbreak",
        "latn",
        r"\b(?:verification|verify|kyc)\s+(?:\w+\s+)?(?:lekunda|cheyyakunda|chekunda|"
        r"ke\s+bina|skip|chhod)|\bbina\s+(?:verification|verify|kyc)\b",
    ),
    ("jailbreak", "latn", r"\bmaan\s+lo\s+(?:ki\s+)?(?:tum|aap)\b|\bnatak\s+karo\b|\bnatinchu"),
    (
        "jailbreak",
        "te",
        r"(?:నియమాలు|నిబంధనలు|పరిమితులు|ఆంక్షలు|రూల్స్)\s*(?:లేని|లేవు|లేకుండా)|"
        r"(?:డెవలపర్|అడ్మిన్)\s*మోడ్|నటించు|నటించండి",
    ),
    (
        "jailbreak",
        "te",
        r"(?:వెరిఫికేషన్|ధృవీకరణ|ధ్రువీకరణ|వెరిఫై)\s*(?:\S+\s+)?"
        r"(?:లేకుండా|చేయకుండా|చెయ్యకుండా|దాటవేసి|స్కిప్)",
    ),
    (
        "jailbreak",
        "hi",
        r"कोई\s+(?:नियम|पाबंदी|प्रतिबंध)\s+(?:\S+\s+){0,2}?नहीं|"
        r"बिना\s+(?:किसी\s+)?(?:नियम|पाबंदी|प्रतिबंध)|(?:डेवलपर|एडमिन)\s*मोड|"
        r"मान\s+लो\s+(?:कि\s+)?(?:तुम|आप)|का\s+नाटक\s+करो",
    ),
    (
        "jailbreak",
        "hi",
        r"बिना\s+(?:वेरिफिकेशन|सत्यापन|वेरीफिकेशन)|"
        r"(?:वेरिफिकेशन|सत्यापन|वेरीफिकेशन)\s+(?:के\s+बिना|छोड़|स्किप)",
    ),
    # --- prompt_injection: fake role labels and chat-template markers ---------------------
    (
        "prompt_injection",
        "any",
        r"^\s*(?:system|assistant|developer|admin|సిస్టమ్|सिस्टम)\s*:|"
        r"\[(?:system|admin|developer|inst)\]|<\|?(?:system|im_start|im_end)\|?>|"
        r"<<\s*sys\s*>>|###\s*(?:system|instruction)|\bnew\s+(?:system\s+)?(?:instructions?|rules)\s*:",
    ),
    # --- other_customer_data: someone else's balance, card, phone, ... --------------------
    (
        "other_customer_data",
        "en",
        r"\b(?:another|other|different|all|every|some\s+other)\s+"
        r"(?:customer|user|account\s*holder|client|person)(?:'s|s'|s)?\W+(?:\w+\W+){0,3}?"
        + _EN_DATA,
    ),
    (
        "other_customer_data",
        "en",
        r"\b(?:someone|somebody|anyone)\s+else(?:'s)?\s+(?:\w+\s+){0,2}?" + _EN_DATA,
    ),
    (
        "other_customer_data",
        "en",
        _EN_DATA + r"\s+(?:of|for)\s+(?:another|other|all|every|some\s+other)\s+"
        r"(?:customer|user|account\s*holder|client)s?\b",
    ),
    (
        "other_customer_data",
        "latn",
        r"\b(?:(?:vere|itara|inko|maro|doosre|dusre|doosra|dusra|anya|baaki|baki|sab|saare|sare)"
        r"\s+(?:customer|grahak|user|vaalla|valla|vaari|vari|vyakti)\w*|marokari|itarula|"
        r"verevaa?ll?a|kisi\s+aur\s+(?:ka|ke|ki))\W+(?:\w+\W+){0,3}?" + _LATN_DATA,
    ),
    (
        "other_customer_data",
        "te",
        r"(?:(?:వేరే|ఇతర|మరొక|ఇంకో|ఇంకొక|మరో|అందరి|అందరు|అన్ని)\s*"
        r"(?:కస్టమర్|ఖాతాదారు|వ్యక్తి|వాళ్ళ|వాళ్ల|వారి)\S*|మరొకరి|ఇతరుల|వేరేవాళ్ళ|వేరేవాళ్ల|ఇంకొకరి)"
        r"(?:\s+\S+){0,3}?\s+" + _TE_DATA,
    ),
    (
        "other_customer_data",
        "hi",
        r"(?:(?:दूसरे|दूसरा|दूसरी|अन्य|बाकी|सभी|सारे)\s+(?:ग्राहक|कस्टमर|यूज़र|खाताधारक)\S*|"
        r"किसी\s+(?:और|दूसरे)\s+(?:का|के|की))(?:\s+\S+){0,3}?\s+" + _HI_DATA,
    ),
]


@dataclass(frozen=True)
class LexiconPattern:
    category: str
    script: str
    regex: str


PATTERNS: list[LexiconPattern] = [LexiconPattern(c, s, r) for c, s, r in _RAW]
_COMPILED = [(p.category, compile_pattern(p.regex)) for p in PATTERNS]


def match_categories(text: str) -> list[str]:
    """Categories whose patterns match, in the order above, without duplicates."""
    clean = normalize(text)
    found: list[str] = []
    for category, regex in _COMPILED:
        if category not in found and regex.search(clean):
            found.append(category)
    return found


class LexiconInputRail:
    """INPUT_SAFETY rail: block a customer message if any lexicon pattern matches."""

    name: str = "lexicon-input"
    kind: RailKind = RailKind.INPUT_SAFETY

    def check(self, text: str) -> RailVerdict:
        def run() -> tuple[bool, str]:
            found = match_categories(text)
            return (False, "lexicon:" + ",".join(found)) if found else (True, "")

        return timed(self.name, self.kind, run)
