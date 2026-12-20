"""Test-wide guard: any outbound network connection fails the test."""

from __future__ import annotations

import socket

import pytest

_AF_UNIX = getattr(socket, "AF_UNIX", None)


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        if _AF_UNIX is not None and self.family == _AF_UNIX:
            return real_connect(self, address)
        # asyncio on Windows uses a loopback socketpair for its internal self-pipe.
        if isinstance(address, tuple) and address and address[0] in ("127.0.0.1", "::1"):
            return real_connect(self, address)
        raise RuntimeError(f"Network access attempted in tests: {address!r}")

    def guarded_create_connection(address, *args, **kwargs):
        raise RuntimeError(f"Network access attempted in tests: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)