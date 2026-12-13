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


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Network access is disabled in tests; use fixtures or httpx.MockTransport.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def outputs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Briefs written by finalize nodes go to a temp folder, never the real outputs/."""
    folder = tmp_path / "outputs"
    monkeypatch.setattr("talent_scout.config.OUTPUT_DIR", str(folder))
    return folder


def load_fixture(name: str) -> dict[str, Any]:
    """A saved Adzuna response: {"request": ..., "status": ..., "body": ...}."""
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
