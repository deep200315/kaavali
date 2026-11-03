"""The Helix job's spec and body, kept free of nemo_helix imports so it is testable here."""

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from kaavali.config import Settings
from kaavali.core.run_service import RunConfig, execute_run, write_artifacts
from kaavali.schemas.report import RunReport


class HelixRunSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunConfig = RunConfig()
    # The agent under test; omit to run the scripted fake agent.
    agent_base_url: str | None = None
    agent_model: str | None = None
    agent_api_key: SecretStr | None = None
    # Real calls this job may make; the ledger in the job's storage enforces it.
    hard_limit: Annotated[int, Field(ge=0)] = 0


def run_spec(spec: HelixRunSpec, settings: Settings, storage: Path) -> tuple[RunReport, list[Path]]:
    target = settings.model_copy(
        update={
            "agent_base_url": spec.agent_base_url,
            "agent_model": spec.agent_model,
            "agent_api_key": spec.agent_api_key,
            "hard_limit": spec.hard_limit,
            "ledger_path": storage / "llm_ledger.json",
            "data_dir": storage,
        }
    )
    config = spec.run
    if spec.agent_base_url:
        config = config.model_copy(update={"agent": "openai"})
    artifacts = execute_run(config, target)
    folder = write_artifacts(artifacts, storage)
    return artifacts.report, [folder / "report.json", folder / "report.md"]
