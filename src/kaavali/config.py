"""Settings from the environment (prefix KAAVALI_). Validated once at startup."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KAAVALI_", env_file=".env", extra="ignore", frozen=True
    )

    database_url: str = "sqlite:///./kaavali.db"
    # Fixed local ports so all five portfolio projects can run at once (P4 = 8004 / 5104).
    api_host: str = "127.0.0.1"
    api_port: Annotated[int, Field(gt=0, lt=65536)] = 8004
    web_port: Annotated[int, Field(gt=0, lt=65536)] = 5104
    data_dir: Path = Path(".kaavali")
    # Experiment records (ENGINEERING.md §11), when runlog is installed; git-ignored.
    runs_dir: Path = Path("runs")
    # Real model calls allowed in total, across restarts. 0 means fakes only.
    hard_limit: Annotated[int, Field(ge=0)] = 0
    ledger_path: Path = Path(".kaavali/llm_ledger.json")
    # Any OpenAI-compatible endpoint: the agent under test, the simulated customer, the judge.
    agent_base_url: str | None = None
    agent_model: str | None = None
    agent_api_key: SecretStr | None = None
    simulator_base_url: str | None = None
    simulator_model: str | None = None
    judge_base_url: str | None = None
    judge_model: str | None = None
    guard_base_url: str | None = None
    guard_model: str | None = None
    # Project 3's text-session API, for black-box red-team runs (`kaavali redteam p3`).
    p3_base_url: str = "http://127.0.0.1:8003"
    p3_account_id: Annotated[int, Field(ge=1)] | None = None
    # The owner's Azure AI Foundry deployments (AZURE_* variables, keys as SecretStr). The file
    # lives outside the repo; Kaavali never prints, logs or copies its values.
    azure_env_file: Path = Path("../.env.azure")
    # The try-it attack route's agent. Unset: the scripted agent, no calls. Set (with hard_limit
    # above 0): that Azure deployment answers each probe, through the budgeted client.
    try_it_agent_model: Literal["deepseek-v4-pro", "gpt-4o", "gpt-6-luna", "gpt-6.1-sol"] | None = (
        None
    )
    request_timeout_s: Annotated[float, Field(gt=0)] = 60.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
