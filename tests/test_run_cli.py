"""The CLI exits with one clear line (no traceback) when a key is missing."""

import pytest

import run


def test_cli_fails_fast_on_missing_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # load_dotenv never overrides variables already set, so a blank value here wins over any local .env.
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    assert run.main([]) == 1
    err = capsys.readouterr().err
    assert "Missing ADZUNA_APP_ID" in err
    assert "Traceback" not in err
