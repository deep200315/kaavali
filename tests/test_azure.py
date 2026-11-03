"""Azure deployments: read only through settings, checked before any call, keys never shown."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from kaavali.cli import app
from kaavali.config import get_settings
from kaavali.core.llm.azure import (
    AzureConfigError,
    AzureModel,
    azure_endpoint,
    load_azure,
    status,
)
from kaavali.core.llm.budget import CallBudget
from kaavali.core.llm.client import ChatClient
from kaavali.core.plan import plan_calls
from kaavali.core.run_service import CUSTOMER_MAX_TURNS, RunConfig
from kaavali.schemas.conversation import Message, Role

FAKE_KEY = "fake-key-for-tests-only"
ENV = f"""
AZURE_GPT4O_BASE_URL=https://example.openai.azure.com/openai/v1
AZURE_GPT4O_API_KEY={FAKE_KEY}
AZURE_GPT4O_DEPLOYMENT=gpt-4o-dep
AZURE_GPT6_BASE_URL=https://example.openai.azure.com/openai/v1/
AZURE_GPT6_API_KEY={FAKE_KEY}
AZURE_SOL_DEPLOYMENT=sol-dep
AZURE_LUNA_DEPLOYMENT=luna-dep
AZURE_DEEPSEEK_BASE_URL=https://example.services.ai.azure.com
AZURE_DEEPSEEK_API_KEY={FAKE_KEY}
AZURE_DEEPSEEK_DEPLOYMENT=deepseek-dep
"""


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env.azure"
    path.write_text(ENV, encoding="utf-8")
    return path


def test_status_never_contains_a_key(env_file: Path) -> None:
    rows = {r.model: r for r in status(load_azure(env_file))}
    assert rows[AzureModel.GPT_4O].base_url_ok and rows[AzureModel.GPT_4O].key_set
    assert not rows[AzureModel.DEEPSEEK_V4_PRO].base_url_ok  # no /openai/v1 path
    assert FAKE_KEY not in str(rows)
    assert FAKE_KEY not in repr(azure_endpoint(AzureModel.GPT_4O, load_azure(env_file)))


def test_misconfigured_deployments_fail_before_any_call(env_file: Path, tmp_path: Path) -> None:
    with pytest.raises(AzureConfigError, match="/openai/v1"):
        azure_endpoint(AzureModel.DEEPSEEK_V4_PRO, load_azure(env_file))
    empty = tmp_path / "empty.env"
    empty.write_text("AZURE_GPT4O_BASE_URL=\nAZURE_GPT4O_API_KEY=\n", encoding="utf-8")
    with pytest.raises(AzureConfigError, match="missing"):
        azure_endpoint(AzureModel.GPT_4O, load_azure(empty))
    with pytest.raises(AzureConfigError, match="missing"):
        azure_endpoint(AzureModel.GPT_4O, load_azure(tmp_path / "absent.env"))


@pytest.mark.parametrize(
    ("model", "reasoning"), [(AzureModel.GPT_4O, False), (AzureModel.GPT_6_1_SOL, True)]
)
def test_request_shape(
    env_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: AzureModel,
    reasoning: bool,
) -> None:
    sent: dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> httpx.Response:
        sent.update(url=url, **kwargs)
        body = {"choices": [{"message": {"content": "సరే, OK"}}], "usage": {}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    client = ChatClient(azure_endpoint(model, load_azure(env_file)), CallBudget(1, tmp_path / "l"))
    client.chat([Message(role=Role.USER, content="hi")], purpose="test", max_tokens=64)
    assert sent["url"] == "https://example.openai.azure.com/openai/v1/chat/completions"
    assert sent["headers"]["api-key"] == FAKE_KEY and "Authorization" not in sent["headers"]
    body = sent["json"]
    if reasoning:
        assert body["max_completion_tokens"] == 64 and "temperature" not in body
    else:
        assert body["max_tokens"] == 64 and body["temperature"] == 0.0


def test_smoke_refuses_without_budget(
    env_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("smoke test reached the network with HARD_LIMIT=0")

    monkeypatch.setattr(httpx, "post", no_network)
    monkeypatch.setenv("KAAVALI_AZURE_ENV_FILE", str(env_file))
    monkeypatch.setenv("KAAVALI_LEDGER_PATH", str(tmp_path / "ledger.json"))
    get_settings.cache_clear()
    try:
        for args in (["models", "smoke", "gpt-4o"], ["models", "smoke", "deepseek-v4-pro"]):
            result = CliRunner().invoke(app, [*args, "--tools"])
            assert result.exit_code == 1, result.output  # budget, or bad URL: no call either way
        listing = CliRunner().invoke(app, ["models", "list"]).output
        assert "gpt-4o-dep" in listing and FAKE_KEY not in listing
    finally:
        get_settings.cache_clear()


def test_call_plan_caps() -> None:
    config = RunConfig(agent="openai", customer="llm", limit=2, trials=1, attack_limit=1)
    plan = plan_calls(config, judge=True)
    roles = {r.role: r for r in plan.roles}
    assert plan.tasks == 8 and plan.attack_prompts == 20  # 1 seed x 5 types x 4 scripts
    assert roles["judge"].expected == roles["judge"].max == 8
    assert roles["customer (LLM)"].max == 8 * (CUSTOMER_MAX_TURNS - 1)
    assert all(r.expected <= r.max for r in plan.roles)
    assert plan.total_expected == sum(r.expected for r in plan.roles)


def test_gpt6_tools_on_chat_completions(env_file: Path) -> None:
    """Confirmed by project C: sol rejects tools on chat completions and rejects effort "none"."""
    azure = load_azure(env_file)
    with pytest.raises(AzureConfigError, match="rejects function tools"):
        azure_endpoint(AzureModel.GPT_6_1_SOL, azure, tools=True)  # refused before any call
    sol_judge = azure_endpoint(AzureModel.GPT_6_1_SOL, azure)  # no tools: reasoning on
    assert sol_judge.reasoning and sol_judge.reasoning_effort is None
    luna = azure_endpoint(AzureModel.GPT_6_LUNA, azure, tools=True)  # untested: "none"
    assert luna.reasoning_effort == "none"
    assert azure_endpoint(AzureModel.GPT_4O, azure, tools=True).reasoning_effort is None


def test_run_refuses_sol_as_agent_without_a_call(
    env_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("reached the network")

    monkeypatch.setattr(httpx, "post", no_network)
    monkeypatch.setenv("KAAVALI_AZURE_ENV_FILE", str(env_file))
    monkeypatch.setenv("KAAVALI_HARD_LIMIT", "5")
    monkeypatch.setenv("KAAVALI_LEDGER_PATH", str(tmp_path / "ledger.json"))
    get_settings.cache_clear()
    try:
        args = ["run", "--agent", "openai", "--agent-model", "gpt-6.1-sol", "--limit", "1"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1 and "rejects function tools" in result.output
        assert not (tmp_path / "ledger.json").exists()
    finally:
        get_settings.cache_clear()
