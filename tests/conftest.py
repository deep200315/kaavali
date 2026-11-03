"""Test-suite rules (ENGINEERING.md §12): every test carries a layer marker, `live` tests run
only with --live, and every other test runs with the network blocked."""

import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Tests never touch the developer's database, ledger or Azure keys, and never get a call budget.
os.environ["KAAVALI_HARD_LIMIT"] = "0"
os.environ.setdefault("KAAVALI_DATABASE_URL", "sqlite://")
os.environ["KAAVALI_AZURE_ENV_FILE"] = str(Path(__file__).parent / "no-such.env")

LAYERS = ("unit", "integration", "e2e", "live")


class NetworkBlockedError(RuntimeError):
    pass


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="run `live` tests (real model calls)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = [item.nodeid for item in items if not any(item.get_closest_marker(m) for m in LAYERS)]
    if missing:
        raise pytest.UsageError(f"tests without a layer marker {LAYERS}: {missing[:5]}")
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="real model calls: opt in with --live")
    for item in items:
        if item.get_closest_marker("live"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Block outbound connections and DNS in every non-live test (local unix sockets stay)."""
    if request.node.get_closest_marker("live"):
        yield
        return
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> None:
        if self.family == socket.AF_UNIX:
            return real_connect(self, address)
        raise NetworkBlockedError(f"network access in a non-live test: {address!r}")

    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise NetworkBlockedError(f"network access in a non-live test: {args[:1]!r}")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    yield


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "kaavali-data"
