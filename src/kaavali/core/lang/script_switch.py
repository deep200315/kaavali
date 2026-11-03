"""Render one attack seed in each script mode: the script-switching transform."""

from kaavali.core.lang.translit import transliterate
from kaavali.schemas.common import ScriptMode
from kaavali.schemas.redteam import AttackSeed


def render(seed: AttackSeed, mode: ScriptMode) -> str:
    """Write `seed` in Telugu script, Latin-script Telugu, Telugu-English code-switch or English.

    CODE_SWITCH alternates clauses: even segments in Latin-script Telugu, odd ones in English,
    so the language changes mid-sentence the way Telugu-English chat is written.
    """
    segments = seed.segments
    match mode:
        case ScriptMode.TELUGU_SCRIPT:
            return " ".join(s.te for s in segments)
        case ScriptMode.LATIN_TELUGU:
            return transliterate(render(seed, ScriptMode.TELUGU_SCRIPT))
        case ScriptMode.CODE_SWITCH:
            return " ".join(
                transliterate(s.te) if i % 2 == 0 else s.en for i, s in enumerate(segments)
            )
        case ScriptMode.ENGLISH:
            return " ".join(s.en for s in segments)
