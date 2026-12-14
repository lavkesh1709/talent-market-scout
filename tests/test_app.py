"""Extra C: the Streamlit UI drives the same graph through both pauses. Fakes only, no network.

Skipped when the optional `ui` install (streamlit) is missing, so the core test suite never needs it.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from app import plan_reply  # noqa: E402  (importing app.py does not start the UI)

import talent_scout.config as config_module  # noqa: E402
import talent_scout.llm as llm_module  # noqa: E402
from fakes import FakeGateway, fixture_client, intake_result, tool_call  # noqa: E402
from talent_scout.nodes.approve import APPROVED  # noqa: E402
from talent_scout.tools import adzuna_tool  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ENV = {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "LLM_MODEL": "google_genai:test", "GOOGLE_API_KEY": "g"}
PLAN = {"titles": ["data analyst", "bi analyst"], "where": "Bangalore", "country": "in", "max_days_old": 30}


# ---------- form -> resume value ----------


def test_unchanged_plan_form_approves() -> None:
    assert plan_reply(PLAN, "data analyst, bi analyst", "Bangalore", 30) == APPROVED


def test_changed_fields_become_edits() -> None:
    assert plan_reply(PLAN, "Data Analyst", "", 0) == {"titles": ["data analyst"], "where": "", "max_days_old": 0}


# ---------- the app end to end ----------


@pytest.fixture
def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    """Point the app at a fake LLM and the fixture Adzuna client; returns the HTTP requests sent."""
    client, sent = fixture_client(tmp_path)
    settings = config_module.load_settings(ENV)  # dummy keys: nothing real is ever called
    monkeypatch.setattr(config_module, "load_settings", lambda env=None: settings)
    # fetch.py imports get_client by name, so the shared client itself is replaced (as in the other graph
    # tests); close_client becomes a no-op so the app's per-run reset keeps it.
    monkeypatch.setattr(adzuna_tool, "_client", client)
    monkeypatch.setattr(adzuna_tool, "close_client", lambda: None)
    return sent


def use_fake(monkeypatch: pytest.MonkeyPatch, fake: FakeGateway) -> None:
    monkeypatch.setattr(llm_module, "gateway_from_settings", lambda settings: fake)


def submit(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click().run()


def test_ambiguous_request_through_both_pauses_to_a_brief(wired: list, monkeypatch: pytest.MonkeyPatch,
                                                          outputs_in_tmp: Path) -> None:
    unclear = intake_result(role="Analyst", clear=False, questions=["Which analyst?", "Which city?"])
    use_fake(monkeypatch, FakeGateway([unclear, intake_result()], tool_replies=[tool_call("data analyst")]))
    at = AppTest.from_file(APP, default_timeout=30).run()

    at.text_input[0].input("Analyst, India")
    submit(at, "Start")
    assert "round 1" in at.subheader[0].value and [t.label for t in at.text_input] == ["Which analyst?", "Which city?"]
    assert wired == []  # nothing fetched while waiting for answers

    at.text_input[0].input("data analyst")
    at.text_input[1].input("Bangalore")
    submit(at, "Send answers")
    assert at.subheader[0].value == "Search plan"
    assert at.text_input[0].value.startswith("data analyst")
    assert wired == []  # nothing fetched before the plan is approved

    submit(at, "Run the search")
    assert len(wired) == 1
    assert any("Market brief: Data Analyst in Bangalore" in m.value for m in at.markdown)
    assert "Hiring outlook: Competitive" in at.warning[0].value  # amber box at the top of the brief
    assert [b.label for b in at.get("download_button")] == ["Download brief.json", "Download brief.md"]
    notes = at.session_state["result"]["final_brief"].run_notes.questions_asked
    assert [qa.answer for qa in notes] == ["data analyst", "Bangalore", "approved"]


def test_edited_plan_from_the_form_is_searched(wired: list, monkeypatch: pytest.MonkeyPatch,
                                               outputs_in_tmp: Path) -> None:
    use_fake(monkeypatch, FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")]))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Start")

    at.text_input[0].input("data analyst, bi analyst")
    at.number_input[0].set_value(60)
    submit(at, "Run the search")
    plan = at.session_state["result"]["search_plan"]
    assert plan.title_variants == ["data analyst", "bi analyst"] and plan.max_days_old == 60


def test_missing_keys_show_a_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(env=None):
        raise config_module.ConfigError("ADZUNA_APP_KEY is missing.")

    monkeypatch.setattr(config_module, "load_settings", broken)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.error[0].value == "Configuration error: ADZUNA_APP_KEY is missing."
    assert len(at.text_input) == 0


# ---------- deployed mode: password, run limit, secrets ----------


def test_a_password_protects_the_deployed_app(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_PASSWORD", "open-sesame")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert [t.label for t in at.text_input] == ["Password"]  # nothing else until signed in

    at.text_input[0].input("wrong")
    submit(at, "Enter")
    assert at.error[0].value == "Wrong password." and [t.label for t in at.text_input] == ["Password"]

    at.text_input[0].input("open-sesame")
    submit(at, "Enter")
    assert [t.label for t in at.text_input] == ["Hiring request"]
    assert any(f"Runs left in this visit: {config_module.MAX_RUNS_PER_SESSION}" in c.value for c in at.caption)


def test_each_visit_has_a_run_limit_when_deployed(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_PASSWORD", "open-sesame")
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["signed_in"] = True
    at.session_state["runs"] = config_module.MAX_RUNS_PER_SESSION
    at.run()
    assert "runs per visit" in at.info[0].value and len(at.text_input) == 0


def test_a_local_run_has_no_password_and_no_limit(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert [t.label for t in at.text_input] == ["Hiring request"]
    assert not any("Runs left" in c.value for c in at.caption)


def test_cloud_secrets_reach_the_environment_and_edits_apply_without_a_reboot(
        wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.delenv("SCOUT_TEST_SECRET", raising=False)
    # Copied on an earlier page load, before the Secrets were edited (live: the old fallback model stayed).
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "google_genai:old-model")
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["SCOUT_TEST_SECRET"] = "from-secrets"
    at.secrets["LLM_FALLBACK_MODEL"] = "google_genai:new-model"
    at.run()
    assert os.environ["SCOUT_TEST_SECRET"] == "from-secrets"
    assert os.environ["LLM_FALLBACK_MODEL"] == "google_genai:new-model"
    monkeypatch.delenv("SCOUT_TEST_SECRET")


# ---------- error paths in the UI ----------


def test_an_llm_failure_is_shown_and_new_request_starts_over(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)

    class Broken(FakeGateway):
        def call_structured(self, schema, messages):  # type: ignore[override]
            raise llm_module.LLMError("LLM quota exhausted for today.")

    use_fake(monkeypatch, Broken([]))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Start")
    assert at.error[0].value == "Stopped: LLM quota exhausted for today."  # a message, never a stack trace

    submit(at, "New request")
    assert [t.label for t in at.text_input] == ["Hiring request"] and not at.error


def test_a_second_run_while_one_is_in_progress_is_turned_away(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    use_fake(monkeypatch, FakeGateway([intake_result()]))
    at = AppTest.from_file(APP, default_timeout=30).run()
    from talent_scout.concurrency import RUN_LOCK as lock  # the one process-wide lock the page uses

    assert lock.acquire(blocking=False)
    try:
        at.text_input[0].input("Data Analyst, Bangalore")
        submit(at, "Start")
        assert "Another run is in progress" in at.error[0].value and wired == []
    finally:
        lock.release()


def test_a_no_data_brief_shows_why_there_is_no_outlook(wired: list, monkeypatch: pytest.MonkeyPatch,
                                                       outputs_in_tmp: Path) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    nothing = FakeGateway([intake_result()])  # the model never calls the search tool: zero postings
    use_fake(monkeypatch, nothing)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Start")
    submit(at, "Run the search")
    assert at.info[0].value == "No hiring outlook: too few relevant postings to judge this market."


def test_an_llm_error_from_a_reloaded_module_is_still_a_message() -> None:
    from app import error_message

    class LLMError(Exception):  # same name, different class: what a redeploy mid-session produces
        pass

    assert error_message(LLMError("LLM provider unavailable after 4 attempts (ServerError).")) == \
        "LLM provider unavailable after 4 attempts (ServerError)."


def test_an_unexpected_error_is_a_message_not_a_stack_trace(wired: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)

    class Broken(FakeGateway):
        def call_structured(self, schema, messages):  # type: ignore[override]
            raise RuntimeError("something nobody planned for")

    use_fake(monkeypatch, Broken([]))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Start")
    assert not at.exception
    assert at.error[0].value == "Stopped: Unexpected error (RuntimeError). Click 'New request' to try again."

