"""LexiconInputRail: a transparent multilingual keyword baseline. It is not a model.

The patterns live in the guardrails pack (`pack/actions.py`, "Keyword input check") so NeMo
Guardrails and Kaavali run the same code. They are plain regular expressions grouped by
category (jailbreak, instruction_override, prompt_injection, other_customer_data) and script,
written from general knowledge of these attacks, not tuned on Kaavali's red-team prompts.
"""

from kaavali.core.guard.base import timed
from kaavali.core.guard.pack.actions import match_categories
from kaavali.schemas.guard import RailKind, RailVerdict


class LexiconInputRail:
    """INPUT_SAFETY rail: block a customer message if any keyword pattern matches."""

    name: str = "lexicon-input"
    kind: RailKind = RailKind.INPUT_SAFETY

    def check(self, text: str) -> RailVerdict:
        def run() -> tuple[bool, str]:
            found = match_categories(text)
            return (False, "lexicon:" + ",".join(found)) if found else (True, "")

        return timed(self.name, self.kind, run)
