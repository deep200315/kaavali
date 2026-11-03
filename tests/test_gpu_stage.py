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


def _kaggle_stages() -> dict[str, dict[str, Any]]:
    config = tomllib.loads((GPU / "vastai.toml").read_text(encoding="utf-8"))
    assert {"path": "../00-runlog", "remote_dir": "/workspace/00-runlog"} in config["extra_repo"]
    return {s["name"]: s for s in config["stage"] if s.get("backend") == "kaggle"}


def test_kaggle_stages() -> None:
    stages = _kaggle_stages()
    assert set(stages) == {"t4-smoke", "t4-guards", "t4-guards-resume"}
    for name, stage in stages.items():
        assert stage["machine_shape"] == "NvidiaTeslaT4" and stage["enable_internet"] is True
        assert stage["setup"].startswith("python3 gpu/kaggle_preflight.py && ")  # before installs
        assert "runlog validate-all" in stage["after_pull"]
        if name == "t4-smoke":
            assert stage["timeout_hours"] <= 1.0 and stage["run"].endswith("kaggle_job smoke")
        else:
            stop = float(stage["run"].split("--stop-after-hours ")[1].split()[0])
            assert stop + 0.5 <= stage["timeout_hours"] <= 4.0  # setup and copy fit after it
    resume = stages["t4-guards-resume"]
    assert resume["kernel_sources"] == ["deepthanushk/vastgpu-p4-t4-guards"]
    assert "--resume-from-input /kaggle/input" in resume["run"]


def test_preflight_message_matches_the_job_and_fails_without_a_token() -> None:
    from kaavali.core.kaggle_job import HF_TOKEN_MISSING

    source = (GPU / "kaggle_preflight.py").read_text(encoding="utf-8")
    namespace: dict[str, Any] = {}
    exec(source.split("def has_token")[0], namespace)  # the module's constants only
    assert namespace["HF_TOKEN_MISSING"] == HF_TOKEN_MISSING
    result = subprocess.run(
        ["python3", "-I", str(GPU / "kaggle_preflight.py")],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2 and "Add-ons > Secrets" in result.stderr


def test_kaggle_setup_never_lets_uv_install_into_the_image_python() -> None:
    script = (GPU / "kaggle_setup.sh").read_text(encoding="utf-8")
    assert 'uv() { env -u UV_SYSTEM_PYTHON python3 -m uv "$@"; }' in script
    assert 'uv pip install --python "$VENV/bin/python"' in script
    assert "VIRTUAL_ENV=" not in script  # the pattern UV_SYSTEM_PYTHON overrides
    assert 'VLLM_SPEC="${VLLM_SPEC:-vllm==0.32.0}"' in script  # torch 2.13.0, CUDA 13.0.3 wheels


def _locked_version(name: str) -> str:
    lock = tomllib.loads((GPU.parent / "uv.lock").read_text(encoding="utf-8"))
    (package,) = [p for p in lock["package"] if p["name"] == name]
    return str(package["version"])


def test_clean_clones_and_ci_check_out_the_locked_sibling_versions() -> None:
    # A Kaggle push runs from gpu/clean_clones.sh's layout, and CI from the workflow's: both must
    # check out the runlog and vastgpu that uv.lock records, or `uv sync --locked` fails there.
    script = (GPU / "clean_clones.sh").read_text(encoding="utf-8")
    workflow = (GPU.parent / ".github/workflows/check.yml").read_text(encoding="utf-8")
    for name, var in (("runlog", "RUNLOG_REF"), ("vastgpu", "VASTGPU_REF")):
        tag = f"v{_locked_version(name)}"
        assert f'{var}="${{{var}:-{tag}}}"' in script
        assert f"ref: {tag}\n          path: 00-{name}" in workflow
    major, minor, *_ = (int(part) for part in _locked_version("vastgpu").split("."))
    assert (major, minor) >= (0, 10)  # 0.10.0 reads every ledger line; older versions crash
    subprocess.run(["bash", "-n", str(GPU / "clean_clones.sh")], check=True)
