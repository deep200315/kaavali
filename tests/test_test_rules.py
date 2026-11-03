"""The suite's own rules: no network outside live tests."""

import socket

import httpx
import pytest

pytestmark = pytest.mark.unit


def test_network_is_blocked() -> None:
    with pytest.raises((RuntimeError, httpx.ConnectError), match=r"network|non-live|connect"):
        httpx.get("http://example.com", timeout=1)


def test_dns_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="non-live"):
        socket.getaddrinfo("example.com", 80)
