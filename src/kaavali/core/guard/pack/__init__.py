"""The NeMo Guardrails pack: a self-contained config folder (see README.md in this folder)."""

from pathlib import Path

PRESETS = ("p3", "guard_models")


def pack_path() -> Path:
    """Folder to pass to `RailsConfig.from_path(...)`: the LLM-free default."""
    return Path(__file__).resolve().parent


def preset_path(name: str) -> Path:
    """An add-on folder to join to the pack: `from_path(pack) + from_path(preset)`."""
    if name not in PRESETS:
        raise ValueError(f"unknown pack preset {name!r}; choose one of: {', '.join(PRESETS)}")
    return pack_path().parent / "pack_presets" / name
