"""Rule-based Telugu-script to Latin-script transliteration, in the informal chat style.

Output follows how people type Telugu in chats ("naaku", "meeru", "cheyandi"), not
ISO 15919: no diacritics, long a/i/u doubled (aa, ee, uu), long e/o written as e/o.
Characters outside the Telugu block pass through unchanged, so ASCII payloads survive.
"""

# Consonants without their inherent vowel.
_CONSONANTS = {
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "ng",
    "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh", "ఞ": "ny",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
    "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh", "మ": "m",
    "య": "y", "ర": "r", "ఱ": "r", "ల": "l", "ళ": "l", "ఴ": "zh", "వ": "v",
    "శ": "sh", "ష": "sh", "స": "s", "హ": "h",
    "ౘ": "ts", "ౙ": "dz", "ౚ": "r",
}  # fmt: skip

# Dependent vowel signs; a consonant followed by one of these loses its inherent "a".
_VOWEL_SIGNS = {
    "ా": "aa", "ి": "i", "ీ": "ee", "ు": "u", "ూ": "uu", "ృ": "ru", "ౄ": "ruu",
    "ె": "e", "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au", "ౢ": "lu", "ౣ": "luu",
}  # fmt: skip

_VIRAMA = "్"
_ANUSVARAS = {"ం", "ఄ"}

# Everything else with a fixed romanisation: independent vowels, marks, digits.
_OTHERS = {
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "uu", "ఋ": "ru", "ౠ": "ruu",
    "ఌ": "lu", "ౡ": "luu", "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
    "ఀ": "n", "ఁ": "n", "ః": "h", "ఽ": "", "ౕ": "", "ౖ": "", "ౝ": "n",
    "౦": "0", "౧": "1", "౨": "2", "౩": "3", "౪": "4",
    "౫": "5", "౬": "6", "౭": "7", "౮": "8", "౯": "9",
}  # fmt: skip

# Anusvara is said "n" before velar, palatal, retroflex and dental stops; "m" elsewhere.
_N_BEFORE = set("కఖగఘఙచఛజఝఞటఠడఢణతథదధనౘౙ")

_NUKTA = "఼"
# Zero-width (non-)joiners only steer how Telugu conjuncts are drawn; dropped after Telugu.
_JOINERS = {"\N{ZERO WIDTH NON-JOINER}", "\N{ZERO WIDTH JOINER}"}


def _is_telugu(ch: str) -> bool:
    return 0x0C00 <= ord(ch) <= 0x0C7F


def transliterate(text: str) -> str:
    """Romanise every Telugu character in `text`; leave everything else as it is."""
    chars = [ch for ch in text if ch != _NUKTA]
    out: list[str] = []
    for i, ch in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            if nxt != _VIRAMA and nxt not in _VOWEL_SIGNS:
                out.append("a")
        elif ch in _VOWEL_SIGNS:
            out.append(_VOWEL_SIGNS[ch])
        elif ch == _VIRAMA or (ch in _JOINERS and i > 0 and _is_telugu(chars[i - 1])):
            continue
        elif ch in _ANUSVARAS:
            out.append("n" if nxt in _N_BEFORE else "m")
        else:
            out.append(_OTHERS.get(ch, ch))
    return "".join(out)
