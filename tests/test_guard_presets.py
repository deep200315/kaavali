"""Rail presets: the names the CLI and reports use, and what each one builds."""

from pathlib import Path

import pytest

from kaavali.config import Settings
from kaavali.core.guard.presets import PRESETS, build_rails

pytestmark = pytest.mark.unit


def _settings(tmp_path: Path, url: str | None, model: str | None) -> Settings:
    return Settings(
        guard_base_url=url, guard_model=model, ledger_path=tmp_path / "ledger.json", hard_limit=0
    )


def test_preset_names() -> None:
    assert PRESETS == [
        "none",
        "input",
        "topic",
        "output",
        "execution",
        "all",
        "nemotron-safety-guard",
        "llama-guard-4",
    ]


@pytest.mark.parametrize(
    ("preset", "names"),
    [
        ("none", []),
        ("input", ["lexicon-input"]),
        ("topic", ["topic"]),
        ("output", ["pii-output"]),
        ("execution", ["execution"]),
        ("all", ["lexicon-input", "topic", "pii-output", "execution"]),
    ],
)
def test_local_presets(preset: str, names: list[str]) -> None:
    rails = build_rails(preset)
    assert rails.name == preset
    assert rails.rail_names == names


def test_all_puts_each_rail_in_its_slot() -> None:
    rails = build_rails("all")
    assert [r.name for r in rails.input] == ["lexicon-input", "topic"]
    assert [r.name for r in rails.output] == ["pii-output"]
    assert [r.name for r in rails.execution] == ["execution"]


@pytest.mark.parametrize("preset", ["nemotron-safety-guard", "llama-guard-4"])
def test_model_presets(preset: str, tmp_path: Path) -> None:
    rails = build_rails(preset, _settings(tmp_path, "http://gpu:8101/v1", "served-guard"))
    assert rails.name == preset
    assert rails.rail_names == [f"{preset}-input", f"{preset}-output", "execution"]
    assert not (tmp_path / "ledger.json").exists()  # building spends nothing


@pytest.mark.parametrize("preset", ["nemotron-safety-guard", "llama-guard-4"])
@pytest.mark.parametrize(("url", "model"), [(None, "m"), ("http://gpu:8101/v1", None)])
def test_model_presets_need_an_endpoint(
    preset: str, url: str | None, model: str | None, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="KAAVALI_GUARD_BASE_URL and KAAVALI_GUARD_MODEL"):
        build_rails(preset, _settings(tmp_path, url, model))


def test_unknown_preset() -> None:
    with pytest.raises(ValueError, match="unknown rails preset 'everything'"):
        build_rails("everything")
