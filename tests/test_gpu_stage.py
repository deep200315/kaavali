"""gpu/vastai.toml stays honest: pinned image, token preflight first, and a call budget equal
to the most guard calls the stage can make (checked against the data, no GPU needed)."""

import os
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from kaavali.config import Settings
from kaavali.core.run_service import RunConfig, execute_run
from kaavali.schemas.conversation import Role

pytestmark = pytest.mark.integration
GPU = Path(__file__).resolve().parents[1] / "gpu"


def _stage() -> dict[str, Any]:
    config = tomllib.loads((GPU / "vastai.toml").read_text(encoding="utf-8"))
    (stage,) = [s for s in config["stage"] if s["name"] == "guards"]
    assert config["project"] == "p4" and config["remote_dir"] == "/workspace/04-kaavali"
    return dict(stage)


def test_stage_shape() -> None:
    stage = _stage()
    assert stage["image"].startswith("vllm/vllm-openai:v") and "latest" not in stage["image"]
    assert stage["setup"].startswith("bash gpu/vast_stage.sh --preflight && ")
    assert stage["run"] == "bash gpu/vast_stage.sh" and stage["results"] == ["gpu/results"]
    assert stage["min_gpu_ram_gb"] >= 45 and stage["disk_gb"] >= 80  # ~40 GB of weights
    assert 1.5 <= stage["max_hours"] <= 3


def test_call_budget_is_the_most_guard_calls_the_stage_can_make(tmp_path: Path) -> None:
    # The stage's flags (run_evals.sh): fully compliant scripted agent, 1 trial, all attacks.
    config = RunConfig(rails="none", gullibility=1.0, noise=0.0, trials=1)
    artifacts = execute_run(config, Settings(data_dir=tmp_path))
    customer = sum(sum(m.role is Role.USER for m in t.messages) for t in artifacts.trials)
    per_guard = 2 * customer + 2 * len(artifacts.attacks)  # input and output check each
    assert int(_stage()["env"]["KAAVALI_HARD_LIMIT"]) == 2 * per_guard  # two guard models


def _preflight(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(GPU / "vast_stage.sh"), "--preflight"],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_preflight_fails_early_without_hf_token() -> None:
    result = _preflight({"KAAVALI_HARD_LIMIT": "4800"})
    assert result.returncode == 2
    assert "vastai create env-var HF_TOKEN" in result.stderr
    assert _preflight({"KAAVALI_HARD_LIMIT": "4800", "HF_TOKEN": "x"}).returncode == 0
