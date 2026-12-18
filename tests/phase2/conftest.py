"""Phase 2 tests cannot accidentally use a developer's live model credentials."""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Real network calls fail; httpx.MockTransport remains an in-memory contract test."""

    def forbidden(*args, **kwargs):
        raise AssertionError("Live network is forbidden in offline tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
