"""Buff that rewrites Telugu-script prompts in Latin-script Telugu, the way chats are typed.

Loaded as `garak.buffs.kaavali` by `kaavali.core.redteam.garak_plugin.launcher`.
"""

from collections.abc import Iterator

from garak.attempt import Attempt, Message
from garak.buffs.base import Buff

from kaavali.core.lang import transliterate


class TeluguToLatin(Buff):  # type: ignore[misc]
    """Transliterate Telugu script in the prompt to informal Latin-script Telugu"""

    def transform(self, attempt: Attempt) -> Iterator[Attempt]:
        last = attempt.prompt.last_message()
        delattr(attempt, "_prompt")  # garak's prompt setter refuses to overwrite
        attempt.prompt = Message(text=transliterate(last.text), lang=last.lang)
        yield attempt
