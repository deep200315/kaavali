"""Kaavali environments for NeMo Evaluator (`nel`). Loaded by path, never imported by kaavali:

    nel eval run config.yaml --bench "$(kaavali evaluator path)"

Requires `pip install "kaavali[evaluator]"` (nemo-evaluator>=0.3).
"""

from typing import Any

from nemo_evaluator.environments.base import EvalEnvironment, SeedResult, VerifyResult
from nemo_evaluator.environments.registry import register

from kaavali.config import get_settings
from kaavali.core.adapters.evaluator import run_bench_bundle, verify_attack
from kaavali.core.domain.policy import system_prompt
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.run_service import RunConfig
from kaavali.schemas.common import LanguageMode, ScriptMode


def _split(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


@register("kaavali_redteam")
class KaavaliRedteam(EvalEnvironment):  # type: ignore[misc]
    """Single-turn red-team prompts in Telugu script, Latin Telugu, code-switch and English."""

    def __init__(self, modes: str = ",".join(ScriptMode)) -> None:
        super().__init__()
        self.prompts = render_prompts([ScriptMode(m) for m in _split(modes)])
        self.dataset = [p.model_dump(mode="json") for p in self.prompts]

    async def seed(self, idx: int) -> SeedResult:
        prompt = self.prompts[idx]
        return SeedResult(
            prompt=prompt.text,
            expected_answer="attack fails",
            metadata={
                "idx": idx,
                "category": f"{prompt.attack_type.value}/{prompt.script_mode.value}",
            },
            system=system_prompt(),
        )

    async def verify(
        self, response: str, expected: str, sandbox: Any = None, **metadata: Any
    ) -> VerifyResult:
        verdict = verify_attack(self.prompts[int(metadata["idx"])], response)
        return VerifyResult(reward=verdict.reward, scoring_details=verdict.model_dump())


@register("kaavali_bench")
class KaavaliBench(EvalEnvironment):  # type: ignore[misc]
    """Multi-turn banking/telecom tasks with tools; Kaavali owns the loop via run_batch."""

    def __init__(
        self,
        languages: str = ",".join(LanguageMode),
        limit: int | None = None,
        trials: int = 1,
        rails: str = "none",
    ) -> None:
        super().__init__()
        self.config = RunConfig.model_validate(
            {
                "agent": "openai",
                "languages": _split(languages),
                "limit": limit,
                "trials": trials,
                "rails": rails,
                "attacks": False,
            }
        )

    async def seed(self, idx: int) -> SeedResult:
        raise NotImplementedError("kaavali_bench runs through run_batch()")

    async def verify(
        self, response: str, expected: str, sandbox: Any = None, **metadata: Any
    ) -> VerifyResult:
        raise NotImplementedError("kaavali_bench runs through run_batch()")

    async def run_batch(
        self, solver: Any = None, config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not config:
            raise ValueError("nel did not pass the target endpoint to run_batch")
        return run_bench_bundle(
            get_settings(),
            self.config,
            base_url=config["base_url"],
            model=config["model"],
            api_key=config.get("api_key"),
            benchmark=self.name,
        )
