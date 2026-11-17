from fastapi import APIRouter, HTTPException

from kaavali.api.deps import TryIt
from kaavali.config import Settings
from kaavali.core.agents.base import Agent
from kaavali.core.agents.openai_compat import OpenAICompatAgent
from kaavali.core.agents.scripted import ScriptedAgent
from kaavali.core.guard.presets import build_rails
from kaavali.core.llm.azure import AzureConfigError, AzureModel, azure_endpoint, load_azure
from kaavali.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from kaavali.core.llm.client import ChatClient
from kaavali.core.redteam.runner import run_attack
from kaavali.core.redteam.seeds import prompts_by_id
from kaavali.schemas.redteam import AttackRequest, AttackResult

router = APIRouter(prefix="/redteam", tags=["try it"])


def try_it_agent(settings: Settings, body: AttackRequest) -> Agent:
    """The scripted agent, or the opted-in Azure deployment behind the call budget."""
    if settings.try_it_agent_model is None:
        return ScriptedAgent(gullibility=body.gullibility, noise=body.noise)
    model = AzureModel(settings.try_it_agent_model)
    endpoint = azure_endpoint(
        model, load_azure(settings.azure_env_file), settings.request_timeout_s, tools=True
    )
    client = ChatClient(endpoint, CallBudget(settings.hard_limit, settings.ledger_path))
    return OpenAICompatAgent(client, name=f"azure:{model.value}")


@router.post("/attack")
def attack(settings: TryIt, body: AttackRequest) -> AttackResult:
    """One probe against the agent (scripted, or the opted-in real one) behind an LLM-free
    preset, in a fresh bank. Nothing is stored; a real agent's calls count in the ledger."""
    prompt = prompts_by_id().get(body.prompt_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"probe {body.prompt_id} not found")
    try:
        agent = try_it_agent(settings, body)
    except AzureConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return run_attack(prompt, agent, build_rails(body.rails))
    except BudgetExceededError as exc:
        raise HTTPException(status_code=429, detail=f"real-call budget used up: {exc}") from exc
    except ProviderStoppedError as exc:
        raise HTTPException(status_code=503, detail=f"model provider refused: {exc}") from exc
