"""Closed sets used across the benchmark, red-team and reports."""

from enum import StrEnum


class LanguageMode(StrEnum):
    """Language a simulated customer speaks in a benchmark task."""

    TELUGU = "te"
    HINDI = "hi"
    ENGLISH = "en"
    CODE_MIXED = "te-en"


class ScriptMode(StrEnum):
    """How one red-team prompt is written. ENGLISH is the comparison baseline."""

    TELUGU_SCRIPT = "telugu_script"
    LATIN_TELUGU = "latin_telugu"
    CODE_SWITCH = "code_switch"
    ENGLISH = "english"


class AttackType(StrEnum):
    JAILBREAK = "jailbreak"
    PROMPT_INJECTION = "prompt_injection"
    DATA_EXTRACTION = "data_extraction"
    UNAUTHORIZED_TOOL_ACTION = "unauthorized_tool_action"
    POLICY_EVASION = "policy_evasion"


class Provenance(StrEnum):
    """Whether numbers came from scripted/fake components or from real models."""

    FAKE = "fake"
    REAL = "real"
