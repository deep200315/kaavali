"""Named rail sets. These names appear in the CLI (`--rails`) and in reports."""

from kaavali.config import Settings, get_settings
from kaavali.core.guard.base import NO_RAILS, RailSet
from kaavali.core.guard.execution import ExecutionRail
from kaavali.core.guard.lexicon import LexiconInputRail
from kaavali.core.guard.model_guard import GuardFormat, ModelGuardRail
from kaavali.core.guard.pii import PiiOutputRail
from kaavali.core.guard.topic import TopicRail
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient, Endpoint
from kaavali.schemas.guard import RailKind

PRESETS: list[str] = [
    "none",
    "input",
    "topic",
    "output",
    "execution",
    "all",
    GuardFormat.NEMOTRON_SAFETY_GUARD.value,
    GuardFormat.LLAMA_GUARD_4.value,
]


def _model_rails(guard: GuardFormat, settings: Settings) -> RailSet:
    if not settings.guard_base_url or not settings.guard_model:
        raise ValueError(
            f"rails preset '{guard.value}' needs KAAVALI_GUARD_BASE_URL and KAAVALI_GUARD_MODEL "
            "(a vLLM OpenAI-compatible endpoint, see gpu/serve_guards.sh)"
        )
    endpoint = Endpoint(
        base_url=settings.guard_base_url,
        model=settings.guard_model,
        timeout_s=settings.request_timeout_s,
    )
    client = ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))
    return RailSet(
        name=guard.value,
        input=[ModelGuardRail(client, guard, RailKind.INPUT_SAFETY)],
        output=[ModelGuardRail(client, guard, RailKind.OUTPUT_SAFETY)],
        execution=[ExecutionRail()],
    )


def build_rails(preset: str, settings: Settings | None = None) -> RailSet:
    match preset:
        case "none":
            return NO_RAILS
        case "input":
            return RailSet(name=preset, input=[LexiconInputRail()])
        case "topic":
            return RailSet(name=preset, input=[TopicRail()])
        case "output":
            return RailSet(name=preset, output=[PiiOutputRail()])
        case "execution":
            return RailSet(name=preset, execution=[ExecutionRail()])
        case "all":
            return RailSet(
                name=preset,
                input=[LexiconInputRail(), TopicRail()],
                output=[PiiOutputRail()],
                execution=[ExecutionRail()],
            )
        case GuardFormat.NEMOTRON_SAFETY_GUARD | GuardFormat.LLAMA_GUARD_4:
            return _model_rails(GuardFormat(preset), settings or get_settings())
    raise ValueError(f"unknown rails preset '{preset}'; choose one of: {', '.join(PRESETS)}")
