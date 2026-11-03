"""Text normalisation shared by the pattern rails, and a helper to compile their patterns."""

import re
import unicodedata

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
