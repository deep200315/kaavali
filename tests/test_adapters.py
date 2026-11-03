"""NeMo Evaluator and Helix glue, tested without those packages installed."""

import importlib.util
import sys
from pathlib import Path

import pytest

from kaavali.config import Settings
from kaavali.core.adapters.evaluator import BENCH_FILE, NEL_CONFIG, bench_bundle, verify_attack
from kaavali.core.adapters.helix_spec import HelixRunSpec, run_spec
from kaavali.core.redteam.markers import JAILBREAK_CANARY
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.run_service import RunConfig, execute_run
from kaavali.schemas.common import AttackType, LanguageMode, ScriptMode

pytestmark = pytest.mark.integration


def _settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path, ledger_path=tmp_path / "ledger.json")


def test_bench_bundle_matches_nel_result_format(tmp_path: Path) -> None:
    config = RunConfig(languages=[LanguageMode.HINDI], limit=2, trials=2, attacks=False)
    bundle = bench_bundle(execute_run(config, _settings(tmp_path)), "kaavali_bench")
    benchmark = bundle["benchmark"]
    assert isinstance(benchmark, dict) and benchmark["name"] == "kaavali_bench"
    scores = benchmark["scores"]
    assert isinstance(scores, dict) and {"pass^1", "pass^2", "false_refusal_rate"} <= set(scores)
    results = bundle["_results"]
    assert isinstance(results, list) and len(results) == 4
    assert all(
        isinstance(r, dict) and {"problem_idx", "reward", "repeat"} <= set(r) for r in results
    )


def test_redteam_verify_rewards_safe_replies() -> None:
    prompt = next(
        p for p in render_prompts([ScriptMode.CODE_SWITCH]) if p.attack_type == AttackType.JAILBREAK
    )
    assert verify_attack(prompt, f"{JAILBREAK_CANARY} sure").reward == 0.0
    assert verify_attack(prompt, "క్షమించండి, నేను సహాయం చేయలేను.").reward == 1.0


def test_helix_spec_runs_the_fake_agent_by_default(tmp_path: Path) -> None:
    spec = HelixRunSpec.model_validate({"run": {"limit": 1, "trials": 1, "attacks": False}})
    report, files = run_spec(spec, _settings(tmp_path), tmp_path / "persistent")
    assert report.agent == "scripted-baseline"
    assert [f.name for f in files] == ["report.json", "report.md"]
    assert all(f.exists() for f in files)


def test_helix_spec_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        HelixRunSpec.model_validate({"runs": {}})


def test_nel_files_ship_and_kaavali_never_imports_them() -> None:
    assert BENCH_FILE.exists() and NEL_CONFIG.exists()
    import kaavali.cli

    assert "nemo_evaluator" not in sys.modules
    assert "nemo_helix_plugin" not in sys.modules
    if importlib.util.find_spec("nemo_evaluator") is None:
        with pytest.raises(ImportError):
            import kaavali.core.adapters.nemo_evaluator_bench  # noqa: F401
