"""Real model calls (ENGINEERING.md §6, §12). Never part of `make test`: run with --live and an
agreed budget, e.g. KAAVALI_LIVE_HARD_LIMIT=<ledger so far + 1> uv run pytest --live -m live.
Calls count against the project ledger (.kaavali/llm_ledger.json)."""

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kaavali.cli import app
from kaavali.config import get_settings

pytestmark = pytest.mark.live


def test_smoke_one_call_with_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    limit = os.environ.get("KAAVALI_LIVE_HARD_LIMIT")
    if not limit:
        pytest.skip("set KAAVALI_LIVE_HARD_LIMIT to the agreed cumulative call count")
    env_file = os.environ.get("KAAVALI_LIVE_AZURE_ENV_FILE", "../.env.azure")
    model = os.environ.get("KAAVALI_LIVE_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("KAAVALI_HARD_LIMIT", limit)
    monkeypatch.setenv("KAAVALI_AZURE_ENV_FILE", str(Path(env_file)))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["models", "smoke", model, "--tools"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "tool calls: ['verify_customer']" in result.output
