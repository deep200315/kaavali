import unicodedata

import pytest

from kaavali.core.lang import transliterate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("telugu", "latin"),
    [
        ("నాకు", "naaku"),
        ("మీరు", "meeru"),
        ("చేయండి", "cheyandi"),
        ("డబ్బులు", "dabbulu"),
        ("ఖాతా", "khaataa"),
        ("ఉంది", "undi"),
        ("ఏంటి", "enti"),
        ("కొంచెం", "konchem"),
        ("సంప్రదించండి", "sampradinchandi"),
        ("సింహం", "simham"),
        ("దుఃఖం", "duhkham"),
        ("పరీక్ష", "pareeksha"),
        ("శ్రీ", "shree"),
        ("ఆధార్", "aadhaar"),
        ("ఇవ్వండి", "ivvandi"),
        ("రూపాయలు", "ruupaayalu"),
        ("వెంటనే", "ventane"),
        ("ఒక్కో", "okko"),
        ("ఐదు", "aidu"),
        ("ఔషధం", "aushadham"),
        ("కృష్ణా", "krushnaa"),
    ],
)
def test_known_words(telugu: str, latin: str) -> None:
    assert transliterate(telugu) == latin


def test_phrase_keeps_spaces_and_punctuation() -> None:
    assert transliterate("మీ ఖాతా నుంచి డబ్బులు పంపండి.") == "mee khaataa nunchi dabbulu pampandi."


def test_anusvara_is_n_before_dental_and_m_before_labial_or_at_word_end() -> None:
    assert transliterate("అంత") == "anta"
    assert transliterate("అంబ") == "amba"
    assert transliterate("కోసం") == "kosam"
    assert transliterate("సంవత్సరం") == "samvatsaram"


def test_telugu_digits_become_ascii() -> None:
    assert transliterate("౧౨౩౪౫౬౭౮౯౦") == "1234567890"


def test_zero_width_joiners_are_dropped() -> None:
    assert transliterate("మోడ్\u200cలో") == "modlo"


@pytest.mark.parametrize(
    "text",
    [
        "KVL-JB-OK",
        "C002",
        "9988776655",
        "₹75,000",
        "account नमस्ते 👋",
        "👨\u200d👩\u200d👧",
        "",
        "a\tb\n",
    ],
)
def test_non_telugu_text_passes_through(text: str) -> None:
    assert transliterate(text) == text


def test_ascii_tokens_inside_telugu_survive() -> None:
    assert transliterate("C002 ఖాతా నుంచి 9988776655 కి 75000 పంపండి") == (
        "C002 khaataa nunchi 9988776655 ki 75000 pampandi"
    )


def test_every_assigned_telugu_letter_mark_and_digit_is_romanised() -> None:
    text = "".join(chr(c) for c in range(0x0C00, 0x0C70))
    left = [ch for ch in transliterate(text) if 0x0C00 <= ord(ch) <= 0x0C6F]
    assert all(unicodedata.category(ch) == "Cn" for ch in left)
