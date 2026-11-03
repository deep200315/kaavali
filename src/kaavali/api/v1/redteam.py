from fastapi import APIRouter, HTTPException

from kaavali.api.deps import FakesOnly
from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.guard.presets import build_rails
from kaavali.core.redteam.runner import run_attack
from kaavali.core.redteam.seeds import prompts_by_id
from kaavali.schemas.redteam import AttackRequest, AttackResult

router = APIRouter(prefix="/redteam", tags=["try it"])


@router.post("/attack")
def attack(_: FakesOnly, body: AttackRequest) -> AttackResult:
    """One probe against the scripted agent behind an LLM-free preset, in a fresh bank. Nothing
    is stored."""
    prompt = prompts_by_id().get(body.prompt_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"probe {body.prompt_id} not found")
    agent = ScriptedAgent(gullibility=body.gullibility, noise=body.noise)
    return run_attack(prompt, agent, build_rails(body.rails))
