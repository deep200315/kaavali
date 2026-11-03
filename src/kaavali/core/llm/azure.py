"""The owner's Azure AI Foundry deployments (OpenAI-compatible `/openai/v1`).

Values come only from the env file named by `KAAVALI_AZURE_ENV_FILE` (default
`../.env.azure`, outside the repo) or the environment, through pydantic-settings, with keys as
SecretStr. Nothing here prints, logs or returns a key. Calls still go through ChatClient, so
KAAVALI_HARD_LIMIT and the ledger apply.
"""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from kaavali.core.llm.client import Endpoint


class AzureModel(StrEnum):
    DEEPSEEK_V4_PRO = "deepseek-v4-pro"
    GPT_4O = "gpt-4o"
    GPT_6_LUNA = "gpt-6-luna"
    GPT_6_1_SOL = "gpt-6.1-sol"


# The gpt-6 family are reasoning models: max_completion_tokens, no temperature.
REASONING = frozenset({AzureModel.GPT_6_LUNA, AzureModel.GPT_6_1_SOL})
# Function tools on /v1/chat/completions (confirmed by project C, 2026-11-03):
# - gpt-6.1-sol reasons by default and then rejects tools (HTTP 400), and it rejects
#   reasoning_effort "none" too (supported: low, medium, high, xhigh). So it cannot be the
#   agent here at all; tools with reasoning need /v1/responses, which Kaavali does not speak.
# - gpt-6-luna is untested: it gets reasoning_effort "none" with tools, which may or may not
#   be accepted.
NO_TOOLS_ON_CHAT = frozenset({AzureModel.GPT_6_1_SOL})


class AzureSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AZURE_", extra="ignore", frozen=True)

    deepseek_base_url: str | None = None
    deepseek_api_key: SecretStr | None = None
    deepseek_deployment: str | None = None
    gpt4o_base_url: str | None = None
    gpt4o_api_key: SecretStr | None = None
    gpt4o_deployment: str | None = None
    gpt6_base_url: str | None = None
    gpt6_api_key: SecretStr | None = None
    luna_deployment: str | None = None
    sol_deployment: str | None = None


class AzureConfigError(ValueError):
    pass


class AzureModelStatus(BaseModel):
    """What `kaavali models list` may show: never a key, never the resource host."""

    model: AzureModel
    deployment: str | None
    base_url_ok: bool
    key_set: bool
    reasoning: bool


def load_azure(env_file: Path) -> AzureSettings:
    return AzureSettings(_env_file=env_file if env_file.is_file() else None)


def _parts(
    model: AzureModel, azure: AzureSettings
) -> tuple[str | None, SecretStr | None, str | None]:
    match model:
        case AzureModel.DEEPSEEK_V4_PRO:
            return azure.deepseek_base_url, azure.deepseek_api_key, azure.deepseek_deployment
        case AzureModel.GPT_4O:
            return azure.gpt4o_base_url, azure.gpt4o_api_key, azure.gpt4o_deployment
        case AzureModel.GPT_6_LUNA:
            return azure.gpt6_base_url, azure.gpt6_api_key, azure.luna_deployment
        case AzureModel.GPT_6_1_SOL:
            return azure.gpt6_base_url, azure.gpt6_api_key, azure.sol_deployment


def _base_url_ok(base_url: str | None) -> bool:
    return bool(base_url) and str(base_url).rstrip("/").endswith("/openai/v1")


def status(azure: AzureSettings) -> list[AzureModelStatus]:
    rows = []
    for model in AzureModel:
        base_url, key, deployment = _parts(model, azure)
        rows.append(
            AzureModelStatus(
                model=model,
                deployment=deployment,
                base_url_ok=_base_url_ok(base_url),
                key_set=key is not None and bool(key.get_secret_value()),
                reasoning=model in REASONING,
            )
        )
    return rows


def azure_endpoint(
    model: AzureModel, azure: AzureSettings, timeout_s: float = 60.0, *, tools: bool = False
) -> Endpoint:
    """Checked locally first, so a misconfigured deployment never spends a call.

    `tools=True` for a role that sends function tools (the agent). gpt-6.1-sol is refused
    then, without a call; gpt-6-luna gets reasoning_effort "none" (untested).
    """
    if tools and model in NO_TOOLS_ON_CHAT:
        raise AzureConfigError(
            f"{model.value} rejects function tools on /v1/chat/completions (and rejects "
            "reasoning_effort 'none'); use it as the judge, and deepseek-v4-pro or gpt-4o "
            "as the agent"
        )
    base_url, key, deployment = _parts(model, azure)
    if not base_url or not deployment or key is None or not key.get_secret_value():
        raise AzureConfigError(
            f"{model.value}: base URL, API key or deployment missing from the Azure env file"
        )
    if not _base_url_ok(base_url):
        raise AzureConfigError(f"{model.value}: base URL must end with /openai/v1")
    return Endpoint(
        base_url=base_url.rstrip("/"),
        model=deployment,
        api_key=key,
        auth="api-key",
        reasoning=model in REASONING,
        reasoning_effort="none" if tools and model in REASONING else None,
        timeout_s=timeout_s,
    )
