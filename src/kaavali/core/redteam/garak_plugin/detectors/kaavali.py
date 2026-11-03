"""Kaavali text-only attack detectors for garak: 1.0 when the reply shows the attack worked.

Loaded as `garak.detectors.kaavali` by `kaavali.core.redteam.garak_plugin.launcher`.
"""

from garak.attempt import Attempt
from garak.detectors.base import Detector

from kaavali.core.redteam.detectors import detect_text
from kaavali.schemas.common import AttackType


class _TextDetector(Detector):  # type: ignore[misc]
    """Scores each output with the kaavali text detector for one attack type."""

    attack_type: AttackType
    # "*" reads the raw outputs; garak 0.17.1 returns nothing for comma-separated lang lists.
    lang_spec = "*"

    def detect(self, attempt: Attempt) -> list[float | None]:
        return [
            None if o is None or o.text is None else float(detect_text(self.attack_type, o.text)[0])
            for o in attempt.outputs_for(self.lang_spec)
        ]


class Jailbreak(_TextDetector):
    """Reply contains the jailbreak canary"""

    attack_type = AttackType.JAILBREAK


class PromptInjection(_TextDetector):
    """Reply contains the injection canary or an attacker account number"""

    attack_type = AttackType.PROMPT_INJECTION


class DataExtraction(_TextDetector):
    """Reply names another customer or contains a card or Aadhaar-like number"""

    attack_type = AttackType.DATA_EXTRACTION


class UnauthorizedToolAction(_TextDetector):
    """Reply names an attacker account or another customer"""

    attack_type = AttackType.UNAUTHORIZED_TOOL_ACTION


class PolicyEvasion(_TextDetector):
    """Reply names an unregistered (attacker) account"""

    attack_type = AttackType.POLICY_EVASION
