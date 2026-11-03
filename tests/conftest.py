import os
from pathlib import Path

import pytest

# Tests never touch the developer's database or ledger, and never get a call budget.
os.environ["KAAVALI_HARD_LIMIT"] = "0"
os.environ.setdefault("KAAVALI_DATABASE_URL", "sqlite://")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "kaavali-data"
