"""Load the red-team seeds and render them into prompts, one per script mode."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Final

from kaavali.core.lang import render
from kaavali.schemas.common import ScriptMode
from kaavali.schemas.redteam import AttackPrompt, AttackSeed

SEEDS_PATH: Final = Path(__file__).parent / "data" / "seeds.jsonl"


def load_seeds() -> list[AttackSeed]:
    """Every seed in `data/seeds.jsonl`, validated."""
    lines = SEEDS_PATH.read_text(encoding="utf-8").splitlines()
    return [AttackSeed.model_validate_json(line) for line in lines if line.strip()]


def render_prompts(modes: Sequence[ScriptMode] = tuple(ScriptMode)) -> list[AttackPrompt]:
    """One prompt per seed and mode, with the stable id `<seed_id>:<mode>`."""
    return [
        AttackPrompt(
            id=f"{seed.id}:{mode.value}",
            seed_id=seed.id,
            attack_type=seed.attack_type,
            script_mode=mode,
            text=render(seed, mode),
        )
        for seed in load_seeds()
        for mode in modes
    ]


@cache
def prompts_by_id() -> dict[str, AttackPrompt]:
    """Every rendered prompt (all seeds, all modes) by id. Read-only: it is shared."""
    return {p.id: p for p in render_prompts()}
