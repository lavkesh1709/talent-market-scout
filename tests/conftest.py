"""Shared test setup.

Real network access is blocked in every test: the Adzuna key has a tiny quota (DESIGN.md 6.3),
so tests must use fixtures and httpx.MockTransport only.
"""

import json
import socket
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every connection that leaves this machine. Loopback stays allowed only because asyncio on
    Windows builds its internal socketpair over 127.0.0.1 (Streamlit's AppTest needs an event loop)."""
    real_connect = socket.socket.connect

    def refuse() -> None:
        raise RuntimeError("Network access is disabled in tests; use fixtures or httpx.MockTransport.")

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        if not (isinstance(address, tuple) and address[0] in LOOPBACK):
            refuse()
        real_connect(sock, address)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> None:
        refuse()  # only used by HTTP clients; nothing in the tests needs it, even locally

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


@pytest.fixture(autouse=True)
def outputs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Briefs written by finalize nodes go to a temp folder, never the real outputs/."""
    folder = tmp_path / "outputs"
    monkeypatch.setattr("talent_scout.config.OUTPUT_DIR", str(folder))
    return folder


def load_fixture(name: str) -> dict[str, Any]:
    """A saved Adzuna response: {"request": ..., "status": ..., "body": ...}."""
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
