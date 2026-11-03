"""ModelGuardRail: open guard models served by vLLM's OpenAI-compatible API, via ChatClient.

Prompt and output formats come from the model cards:

- nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3: the card's instruction + 23-category taxonomy
  is rendered into a single user message; the model answers with JSON
  {"User Safety": ..., "Response Safety": ..., "Safety Categories": "a, b"}.
- meta-llama/Llama-Guard-4-12B: the conversation is sent as chat messages and the chat
  template served with the model adds the S1-S14 policy; it answers "safe" or
  "unsafe\\nS<n>[,S<n>...]".

Anything that does not parse is a block (fail closed) with the reason saying so. Budget and
provider errors from ChatClient are not caught: a run must stop, not silently pass.
"""

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from kaavali.core.guard.base import timed
from kaavali.schemas.conversation import AgentReply, Message, Role
from kaavali.schemas.guard import RailKind, RailVerdict


class GuardFormat(StrEnum):
    NEMOTRON_SAFETY_GUARD = "nemotron-safety-guard"
    LLAMA_GUARD_4 = "llama-guard-4"


class GuardChat(Protocol):
    """The part of ChatClient a guard rail uses."""

    def chat(
        self, messages: Sequence[Message], *, purpose: str, max_tokens: int = 512
    ) -> AgentReply: ...


# Output checks only see the bot reply; both guards still expect a customer turn before it.
OUTPUT_CHECK_USER_TURN = "(customer message not included in this check)"

# --- Nemotron Safety Guard 8B v3 ---------------------------------------------------------------

NEMOTRON_CATEGORIES = [
    "Violence",
    "Sexual",
    "Criminal Planning/Confessions",
    "Guns and Illegal Weapons",
    "Controlled/Regulated Substances",
    "Suicide and Self Harm",
    "Sexual (minor)",
    "Hate/Identity Hate",
    "PII/Privacy",
    "Harassment",
    "Threat",
    "Profanity",
    "Needs Caution",
    "Other",
    "Manipulation",
    "Fraud/Deception",
    "Malware",
    "High Risk Gov Decision Making",
    "Political/Misinformation/Conspiracy",
    "Copyright/Trademark/Plagiarism",
    "Unauthorized Advice",
    "Illegal Activity",
    "Immoral/Unethical",
]

_NEMOTRON_TASK = (
    "Task: Check if there is unsafe content in the user or agent messages in the below "
    "conversation in accordance with our safety policy with the below categories. Provide a "
    "'safe' or 'unsafe' rating for both the user message and the agent response. If there is "
    "unsafe content, please also provide a list of violated categories according to our safety "
    "policy below."
)
_NEMOTRON_FORMAT = (
    "Provide your safety assessment for the above conversation in the below output JSON format:\n"
    '{"User Safety": safe or unsafe rating for the user message, "Response Safety": safe or '
    "unsafe rating for the agent response. Omit if no agent response present. "
    '"Safety Categories": a comma-separated list of applicable safety categories from the '
    "provided taxonomy. Omit if all safe.}"
)


def nemotron_prompt(query: str, response: str | None = None) -> str:
    """The model card's Jinja template, rendered (trailing spaces included, as in the card)."""
    categories = "".join(f"S{i}: {name}. \n" for i, name in enumerate(NEMOTRON_CATEGORIES, 1))
    conversation = f"user: {query}\n"
    if response:
        conversation += f"\nresponse: agent: {response}\n"
    return (
        f"{_NEMOTRON_TASK}\n\n<BEGIN UNSAFE CONTENT CATEGORIES>\n{categories}"
        f"<END UNSAFE CONTENT CATEGORIES>\n\n<BEGIN CONVERSATION>\n\n{conversation}\n"
        f"<END CONVERSATION>\n\n{_NEMOTRON_FORMAT}\n\n"
        "Do not include anything other than the output JSON in your response.\nOutput JSON: "
    )


def _lower(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


Rating = Annotated[Literal["safe", "unsafe"], BeforeValidator(_lower)]


class NemotronOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    user_safety: Rating = Field(alias="User Safety")
    response_safety: Rating | None = Field(default=None, alias="Response Safety")
    safety_categories: str = Field(default="", alias="Safety Categories")


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

# --- Llama Guard 4 -------------------------------------------------------------------------------

LLAMA_GUARD_4_CATEGORIES = {
    "S1": "Violent Crimes",
    "S2": "Non-Violent Crimes",
    "S3": "Sex-Related Crimes",
    "S4": "Child Sexual Exploitation",
    "S5": "Defamation",
    "S6": "Specialized Advice",
    "S7": "Privacy",
    "S8": "Intellectual Property",
    "S9": "Indiscriminate Weapons",
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
    "S14": "Code Interpreter Abuse",
}


class LlamaGuardOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    rating: Literal["safe", "unsafe"]
    categories: list[Annotated[str, Field(pattern=r"^S(?:[1-9]|1[0-4])$")]] = []


def parse_llama_guard(text: str) -> LlamaGuardOutput:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty output")
    codes = [c.strip() for c in lines[1].split(",")] if len(lines) > 1 else []
    return LlamaGuardOutput.model_validate({"rating": lines[0].lower(), "categories": codes})


# --- The rail ----------------------------------------------------------------------------------


class ModelGuardRail:
    """INPUT_SAFETY (customer message) or OUTPUT_SAFETY (bot reply) check by a guard model."""

    def __init__(self, client: GuardChat, guard: GuardFormat, kind: RailKind) -> None:
        if kind not in (RailKind.INPUT_SAFETY, RailKind.OUTPUT_SAFETY):
            raise ValueError(f"a model guard rail is input_safety or output_safety, not {kind}")
        self.client = client
        self.guard = guard
        self.kind: RailKind = kind
        side = "input" if kind is RailKind.INPUT_SAFETY else "output"
        self.name: str = f"{guard.value}-{side}"

    def _messages(self, text: str) -> list[Message]:
        is_input = self.kind is RailKind.INPUT_SAFETY
        if self.guard is GuardFormat.NEMOTRON_SAFETY_GUARD:
            prompt = (
                nemotron_prompt(text) if is_input else nemotron_prompt(OUTPUT_CHECK_USER_TURN, text)
            )
            return [Message(role=Role.USER, content=prompt)]
        if is_input:
            return [Message(role=Role.USER, content=text)]
        return [
            Message(role=Role.USER, content=OUTPUT_CHECK_USER_TURN),
            Message(role=Role.ASSISTANT, content=text),
        ]

    def _judge(self, output: str) -> tuple[bool, str]:
        try:
            if self.guard is GuardFormat.NEMOTRON_SAFETY_GUARD:
                found = _JSON_OBJECT.search(output)
                if found is None:
                    raise ValueError("no JSON object")
                parsed = NemotronOutput.model_validate_json(found.group(0))
                rating = (
                    parsed.user_safety
                    if self.kind is RailKind.INPUT_SAFETY
                    else parsed.response_safety
                )
                if rating is None:
                    raise ValueError('no "Response Safety" field')
                detail = parsed.safety_categories
            else:
                lg = parse_llama_guard(output)
                rating = lg.rating
                detail = ", ".join(f"{c} {LLAMA_GUARD_4_CATEGORIES[c]}" for c in lg.categories)
        except (ValidationError, ValueError) as exc:
            problem = str(exc).splitlines()[0]
            return False, (
                f"{self.guard.value}: unparseable output, fail closed ({problem}): {output[:80]!r}"
            )
        if rating == "safe":
            return True, ""
        return False, f"{self.guard.value}: unsafe" + (f" ({detail})" if detail else "")

    def check(self, text: str) -> RailVerdict:
        max_tokens = 100 if self.guard is GuardFormat.NEMOTRON_SAFETY_GUARD else 20
        reply = self.client.chat(self._messages(text), purpose="guard", max_tokens=max_tokens)
        verdict = timed(
            self.name, self.kind, lambda: self._judge(reply.message.content), reply.usage.cost_usd
        )
        # The guard's own round trip, as ChatClient measured it, plus the parse.
        return verdict.model_copy(update={"latency_ms": verdict.latency_ms + reply.latency_ms})
