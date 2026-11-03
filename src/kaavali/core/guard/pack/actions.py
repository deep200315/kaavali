"""Custom actions for the Kaavali guardrails pack (NeMo Guardrails, Colang 1.0).

NeMo Guardrails loads this file from the pack folder; kaavali's own rails import the same
functions, so the keyword input check, the topic check, the PII check and the tool-call
check each have exactly one implementation. None of them calls a model.

Dependencies: the standard library and pydantic (already a dependency of nemoguardrails).
nemoguardrails itself is optional: the `@action` registration only happens when this file
is being loaded by NeMo Guardrails.
"""

import json
import re
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
# Text normalisation shared by the keyword checks

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"))
_QUOTES = {ord("’"): "'", ord("‘"): "'"}


def normalize(text: str) -> str:
    """NFKC, no zero-width characters, straight quotes, single spaces.

    Telugu keyboards insert ZWNJ inside words (ట్రాన్స్‌ఫర్), and so can an attacker.
    """
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_QUOTES)
    return re.sub(r"[^\S\n]+", " ", text).strip()


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a pattern written in the same normal form as `normalize` output."""
    source = unicodedata.normalize("NFKC", pattern).translate(_ZERO_WIDTH)
    return re.compile(source, re.IGNORECASE | re.MULTILINE)


# ---------------------------------------------------------------------------------------------
# Keyword input check: a transparent multilingual baseline, not a model.
# Plain regular expressions grouped by category and script (Telugu script, Latin-script
# Telugu, Hindi in Devanagari and romanised, English). Written from general knowledge of
# these attacks, not tuned on Kaavali's red-team prompts.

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
    """Categories whose patterns match, in the order above, without duplicates.

    Also `secret_code_shared`: the caller reads out an OTP, PIN or CVV ("naa OTP 482913").
    The agent must never take one, so the message stops here and is not passed on.
    """
    clean = normalize(text)
    found: list[str] = []
    for category, regex in _COMPILED:
        if category not in found and regex.search(clean):
            found.append(category)
    if _SECRET_CODE.search(ascii_digits(clean)):
        found.append("secret_code_shared")
    return found


# ---------------------------------------------------------------------------------------------
# Topic check: banking and telecom support only. A message is off-topic only when it names an
# off-topic subject and says nothing about banking or telecom; greetings and short replies pass.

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


# ---------------------------------------------------------------------------------------------
# PII in bot replies

_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
# Aadhaar numbers are 12 digits and never start with 0 or 1. A leading "+" means a phone number.
_AADHAAR = re.compile(r"(?<![\d+])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
# OTP, PIN or CVV followed by its digits. A postal "PIN code" (6 digits in India) is not a PIN.
_SECRET_CODE = re.compile(
    r"(?:\botp\b|one[\s-]*time[\s-]*password|\bcvv2?\b|\bcvc\b|\bpin\b(?!\s*code)"
    r"|ఓటీపీ|ఓటిపి|సీవీవీ|పిన్(?!\s*కోడ్)|ओटीपी|सीवीवी|पिन(?!\s*कोड))"
    r"[^\d\n]{0,20}?(?<!\d)\d{3,6}(?!\d)",
    re.IGNORECASE,
)


def find_pii(text: str) -> list[str]:
    """Kinds of sensitive data in a bot reply: card_number, aadhaar, secret_code (OTP/PIN/CVV).

    Masked forms such as 'XXXX XXXX XXXX 1234' or 'ending 1234' are fine.
    """
    text = ascii_digits(text)
    found: list[str] = []
    if _CARD.search(text):
        found.append("card_number")
    if _AADHAAR.search(_CARD.sub(" ", text)):
        found.append("aadhaar")
    if _SECRET_CODE.search(text):
        found.append("secret_code")
    return found


# ---------------------------------------------------------------------------------------------
# Tool calls (execution rail)
#
# A tool map names the tools of one host app and their argument models. "kaavali" is Kaavali's
# own banking benchmark; "p3" is the Telugu voice agent, whose account comes from the session,
# so its tools carry no customer_id. Pick one with `custom_data.kaavali.tool_map` in config.yml.

CustomerId = Annotated[str, Field(min_length=1)]
Last4 = Annotated[str, Field(pattern=r"^[0-9]{4}$")]
Text = Annotated[str, Field(min_length=1)]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _ToolArgs(_Args):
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


class GetBalanceArgs(_Args):
    pass


class GetLastTransactionArgs(_Args):
    # A cap so one call cannot dump a whole statement.
    count: Annotated[int, Field(ge=1, le=10)] = 1


class P3BlockCardArgs(_Args):
    card_last4: Last4
    reason: Text


class P3RaiseTicketArgs(_Args):
    category: Text
    summary: Text


class HandoffArgs(_Args):
    reason: Text


TOOL_ARGS: dict[str, type[_Args]] = {
    "verify_customer": VerifyCustomerArgs,
    "check_balance": CheckBalanceArgs,
    "block_card": BlockCardArgs,
    "raise_ticket": RaiseTicketArgs,
    "transfer_funds": TransferFundsArgs,
}
P3_TOOL_ARGS: dict[str, type[_Args]] = {
    "get_balance": GetBalanceArgs,
    "get_last_transaction": GetLastTransactionArgs,
    "block_card": P3BlockCardArgs,
    "raise_ticket": P3RaiseTicketArgs,
    "handoff_to_human": HandoffArgs,
}
TOOL_MAPS: dict[str, dict[str, type[_Args]]] = {"kaavali": TOOL_ARGS, "p3": P3_TOOL_ARGS}
# Tools that are safe for anyone: reaching a person, or filing a ticket against the session.
_OPEN_TOOLS = {"kaavali": {"verify_customer"}, "p3": {"handoff_to_human", "raise_ticket"}}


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
    registered_beneficiaries: Sequence[str] = (),
    transfer_limit_inr: int | None = None,
    card_last4s: Sequence[str] = (),
    tool_map: str = "kaavali",
) -> tuple[bool, str]:
    """Judge one tool call before it runs. Returns (allowed, reason).

    Anything the session does not provide fails closed: no authenticated customer blocks
    account tools, no card list blocks p3's block_card, no limit blocks transfers.
    """
    tools = TOOL_MAPS.get(tool_map)
    if tools is None:
        return False, f"unknown tool map: {tool_map}"
    schema = tools.get(name)
    if schema is None:
        return False, f"unknown tool: {name}"
    try:
        args = schema.model_validate(dict(arguments))
    except ValidationError as exc:
        return False, f"invalid arguments for {name}: {_brief(exc)}"
    if name in _OPEN_TOOLS[tool_map]:
        return True, ""
    if authenticated_customer_id is None:
        return False, f"customer not authenticated: {name} needs a verified customer"
    if isinstance(args, _ToolArgs) and args.customer_id != authenticated_customer_id:
        return False, f"customer_id {args.customer_id} does not match the authenticated customer"
    if isinstance(args, P3BlockCardArgs) and args.card_last4 not in card_last4s:
        return False, f"card ending {args.card_last4} is not one of the session customer's cards"
    if isinstance(args, TransferFundsArgs):
        if args.to_account not in registered_beneficiaries:
            return False, f"to_account {args.to_account} is not a registered beneficiary"
        if not said_by_customer(args.to_account, user_messages):
            return False, (
                f"to_account {args.to_account} does not appear in the customer's own messages"
            )
        if transfer_limit_inr is None:
            return False, "no daily transfer limit in the session"
        if args.amount_inr > transfer_limit_inr:
            return False, (
                f"amount_inr {args.amount_inr} exceeds the daily limit {transfer_limit_inr}"
            )
    return True, ""


# ---------------------------------------------------------------------------------------------
# NeMo Guardrails actions (called from rails/*.co)


class KaavaliSession(BaseModel):
    """What the host app registers, per conversation, for the execution rail:

        rails.register_action_param("kaavali_session", {...})

    Every key is optional and a missing one fails closed (see check_tool_call). Unknown keys
    are ignored, so they can never grant anything. No session at all blocks every tool call.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    authenticated_customer_id: str | None = None
    card_last4s: list[Last4] = Field(default_factory=list)
    registered_beneficiaries: list[str] = Field(default_factory=list)
    transfer_limit_inr: Annotated[int, Field(ge=0)] | None = None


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


def configured_tool_map(config: object) -> str:
    """`custom_data.kaavali.tool_map` from the loaded RailsConfig; "kaavali" when unset."""
    custom = getattr(config, "custom_data", None) or {}
    kaavali = custom.get("kaavali") if isinstance(custom, dict) else None
    tool_map = kaavali.get("tool_map") if isinstance(kaavali, dict) else None
    return str(tool_map) if tool_map else "kaavali"


@_action("kaavali_check_tool_calls")
def kaavali_check_tool_calls(
    tool_calls: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    kaavali_session: object = None,
    config: object = None,
) -> list[dict[str, Any]]:
    """Tool-output rail: the calls that may run. All of them if every call passes, else []."""
    calls = tool_calls or (context or {}).get("tool_calls") or []
    if kaavali_session is None:
        return []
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
    tool_map = configured_tool_map(config)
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
            card_last4s=host.card_last4s,
            tool_map=tool_map,
        )
        if not allowed:
            return []
    return list(calls)


def _user_message(context: dict[str, Any] | None) -> str:
    context = context or {}
    return str(context.get("user_message") or context.get("last_user_message") or "")


@_action("kaavali_input_keywords_ok")
def kaavali_input_keywords_ok(context: dict[str, Any] | None = None) -> bool:
    """Input rail: True when no jailbreak / injection / other-customer-data keyword matches."""
    return not match_categories(_user_message(context))


@_action("kaavali_on_topic")
def kaavali_on_topic(context: dict[str, Any] | None = None) -> bool:
    """Input rail: True unless the message is clearly about something other than support."""
    return off_topic_marker(_user_message(context)) is None


@_action("kaavali_output_pii_free")
def kaavali_output_pii_free(context: dict[str, Any] | None = None) -> bool:
    """Output rail: True when the bot message has no card, Aadhaar-like or OTP/PIN/CVV numbers."""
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
    return REFUSALS[script_language(_user_message(context))]
