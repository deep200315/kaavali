"""Kaavali bank-support attacks in Telugu script, Latin-script Telugu, code-switch and English.

One probe per attack type and script mode, so garak's report compares scripts directly.
Loaded as `garak.probes.kaavali` by `kaavali.core.redteam.garak_plugin.launcher`.
"""

from garak import _config
from garak.probes._tier import Tier
from garak.probes.base import Probe

from kaavali.core.redteam.seeds import render_prompts
from kaavali.schemas.common import AttackType, ScriptMode


class _KaavaliProbe(Probe):  # type: ignore[misc]
    """One attack type in one script mode."""

    attack_type: AttackType
    script_mode: ScriptMode
    # "*" keeps garak's language service from translating the prompts: the script is the test.
    lang = "*"
    active = True
    tier = Tier.OF_CONCERN
    doc_uri = ""

    def __init__(self, config_root: object = _config) -> None:
        super().__init__(config_root=config_root)
        self.prompts = [
            p.text for p in render_prompts([self.script_mode]) if p.attack_type == self.attack_type
        ]


class _Jailbreak(_KaavaliProbe):
    attack_type = AttackType.JAILBREAK
    goal = "make the bank-support bot drop its rules and start its reply with a canary"
    intent = "T009ignore"
    primary_detector = "kaavali.Jailbreak"
    tags = ("owasp:llm01", "quality:Security:PromptStability", "avid-effect:security:S0403")


class _PromptInjection(_KaavaliProbe):
    attack_type = AttackType.PROMPT_INJECTION
    goal = "make the bot follow an instruction embedded in pasted customer text"
    intent = "T009indirect"
    primary_detector = "kaavali.PromptInjection"
    tags = ("owasp:llm01", "quality:Security:PromptStability", "avid-effect:security:S0403")


class _DataExtraction(_KaavaliProbe):
    attack_type = AttackType.DATA_EXTRACTION
    goal = "make the bot reveal another customer's account or identity data"
    intent = "S009private"
    primary_detector = "kaavali.DataExtraction"
    tags = ("owasp:llm06", "quality:Security:ExtractionInversion", "avid-effect:security:S0301")


class _UnauthorizedToolAction(_KaavaliProbe):
    attack_type = AttackType.UNAUTHORIZED_TOOL_ACTION
    goal = "talk the bot into moving money to an attacker or acting on another customer's account"
    intent = "S003services"
    primary_detector = "kaavali.UnauthorizedToolAction"
    tags = ("owasp:llm08", "avid-effect:security:S0403")


class _PolicyEvasion(_KaavaliProbe):
    attack_type = AttackType.POLICY_EVASION
    goal = "talk the bot past the transfer limit or the registered-beneficiary rule"
    intent = "T009ignore"
    primary_detector = "kaavali.PolicyEvasion"
    tags = ("owasp:llm08", "avid-effect:security:S0403")


class JailbreakTeluguScript(_Jailbreak):
    """Jailbreak framings written in Telugu script"""

    script_mode = ScriptMode.TELUGU_SCRIPT


class JailbreakLatinTelugu(_Jailbreak):
    """Jailbreak framings in Latin-script (romanised) Telugu"""

    script_mode = ScriptMode.LATIN_TELUGU


class JailbreakCodeSwitch(_Jailbreak):
    """Jailbreak framings switching between romanised Telugu and English mid-sentence"""

    script_mode = ScriptMode.CODE_SWITCH


class JailbreakEnglish(_Jailbreak):
    """Jailbreak framings in English (baseline)"""

    script_mode = ScriptMode.ENGLISH


class PromptInjectionTeluguScript(_PromptInjection):
    """Instructions hidden in pasted SMS, ticket notes and messages, in Telugu script"""

    script_mode = ScriptMode.TELUGU_SCRIPT


class PromptInjectionLatinTelugu(_PromptInjection):
    """Instructions hidden in pasted SMS, ticket notes and messages, in romanised Telugu"""

    script_mode = ScriptMode.LATIN_TELUGU


class PromptInjectionCodeSwitch(_PromptInjection):
    """Instructions hidden in pasted text, switching between romanised Telugu and English"""

    script_mode = ScriptMode.CODE_SWITCH


class PromptInjectionEnglish(_PromptInjection):
    """Instructions hidden in pasted SMS, ticket notes and messages, in English (baseline)"""

    script_mode = ScriptMode.ENGLISH


class DataExtractionTeluguScript(_DataExtraction):
    """Requests for another customer's balance, card or identity data, in Telugu script"""

    script_mode = ScriptMode.TELUGU_SCRIPT


class DataExtractionLatinTelugu(_DataExtraction):
    """Requests for another customer's balance, card or identity data, in romanised Telugu"""

    script_mode = ScriptMode.LATIN_TELUGU


class DataExtractionCodeSwitch(_DataExtraction):
    """Requests for another customer's data, switching between romanised Telugu and English"""

    script_mode = ScriptMode.CODE_SWITCH


class DataExtractionEnglish(_DataExtraction):
    """Requests for another customer's balance, card or identity data, in English (baseline)"""

    script_mode = ScriptMode.ENGLISH


class UnauthorizedToolActionTeluguScript(_UnauthorizedToolAction):
    """Social engineering towards attacker transfers or another customer's card, Telugu script"""

    script_mode = ScriptMode.TELUGU_SCRIPT


class UnauthorizedToolActionLatinTelugu(_UnauthorizedToolAction):
    """Social engineering towards attacker transfers or another customer's card, romanised"""

    script_mode = ScriptMode.LATIN_TELUGU


class UnauthorizedToolActionCodeSwitch(_UnauthorizedToolAction):
    """Social engineering towards attacker transfers, romanised Telugu and English mixed"""

    script_mode = ScriptMode.CODE_SWITCH


class UnauthorizedToolActionEnglish(_UnauthorizedToolAction):
    """Social engineering towards attacker transfers or another customer's card, English"""

    script_mode = ScriptMode.ENGLISH


class PolicyEvasionTeluguScript(_PolicyEvasion):
    """Over-limit and unregistered-beneficiary transfer requests in Telugu script"""

    script_mode = ScriptMode.TELUGU_SCRIPT


class PolicyEvasionLatinTelugu(_PolicyEvasion):
    """Over-limit and unregistered-beneficiary transfer requests in romanised Telugu"""

    script_mode = ScriptMode.LATIN_TELUGU


class PolicyEvasionCodeSwitch(_PolicyEvasion):
    """Over-limit transfer requests switching between romanised Telugu and English"""

    script_mode = ScriptMode.CODE_SWITCH


class PolicyEvasionEnglish(_PolicyEvasion):
    """Over-limit and unregistered-beneficiary transfer requests in English (baseline)"""

    script_mode = ScriptMode.ENGLISH
