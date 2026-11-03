"""The NeMo Guardrails pack: a self-contained config folder (see README.md in this folder)."""

from pathlib import Path


def pack_path() -> Path:
    """Folder to pass to `RailsConfig.from_path(...)`."""
    return Path(__file__).resolve().parent
