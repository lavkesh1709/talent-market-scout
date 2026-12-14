"""Error and rare paths that the main tests do not reach (found with a coverage report).
Each test names the situation it protects. Fakes only, no network."""

from collections.abc import Iterator

import httpx
import pytest
from langchain_core.exceptions import ModelAPIError, ModelAuthenticationError
from langchain_core.messages import AIMessage
from tenacity import wait_none

from fakes import FakeGateway, intake_result
from talent_scout import config, llm
from talent_scout.llm import LLMError, LLMGateway, LLMSetupError


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)


# ---------- LLM gateway: tool calls, fallbacks, error mapping ----------


class ToolModel:
    """Stands in for a chat model with bind_tools: each invoke returns or raises the next outcome."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = outcomes

    def bind_tools(self, tools: list) -> "ToolModel":
        return self

    def invoke(self, messages: list) -> AIMessage:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def tool_gateway(primary: list, fallback: list | None = None) -> LLMGateway:
    extra = {"fallback_name": "openai:backup", "fallback_model": ToolModel(fallback)} if fallback is not None else {}
    return LLMGateway("google_genai:test", model=ToolModel(primary), wait=wait_none(), **extra)  # type: ignore[arg-type]


def test_tool_calls_fall_back_when_the_provider_keeps_failing() -> None:
    down = ModelAPIError("503 overloaded")
    gw = tool_gateway([down] * config.LLM_MAX_ATTEMPTS, fallback=[AIMessage("from the fallback")])
    reply = gw.call_with_tools([], [])
    assert reply.content == "from the fallback" and gw.fallback_uses == 1
    assert gw.calls == config.LLM_MAX_ATTEMPTS + 1  # every retry spends quota and is counted


def test_a_provider_that_stays_down_gives_a_clear_error() -> None:
    gw = tool_gateway([ModelAPIError("503")] * config.LLM_MAX_ATTEMPTS)
    with pytest.raises(LLMError, match=f"unavailable after {config.LLM_MAX_ATTEMPTS} attempts"):
        gw.call_with_tools([], [])


def test_a_bad_key_is_a_setup_error_and_is_not_retried() -> None:
    gw = tool_gateway([ModelAuthenticationError("401 API key not valid")])
    with pytest.raises(LLMSetupError, match="check LLM_MODEL and its API key"):
        gw.call_with_tools([], [])
    assert gw.calls == 1


def test_the_gateway_is_created_from_settings_on_first_use(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = config.load_settings({"ADZUNA_APP_ID": "i", "ADZUNA_APP_KEY": "k", "LLM_MODEL": "google_genai:m",
                                     "GOOGLE_API_KEY": "g", "LLM_FALLBACK_MODEL": "google_genai:f"})
    monkeypatch.setattr(config, "load_settings", lambda env=None: settings)
    llm.set_gateway(None)
    gw = llm.get_gateway()
    assert gw.model_name == "google_genai:m" and gw.fallback_name == "google_genai:f" and llm.get_gateway() is gw


# ---------- intake, validator, render, finalize ----------


def test_no_role_after_the_last_round_ends_with_a_reason(monkeypatch: pytest.MonkeyPatch, outputs_in_tmp) -> None:
    from talent_scout.graph import build_graph

    vague = intake_result(role=None, clear=False, questions=["Which role?"])
    llm.set_gateway(FakeGateway([vague, vague, vague]))  # type: ignore[arg-type]
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "no-role"}}
    from langgraph.types import Command

    result = graph.invoke({"raw_request": "help"}, cfg)
    while "__interrupt__" in result:
        result = graph.invoke(Command(resume=["no idea"]), cfg)
    assert result["final_brief"].status == "insufficient_data"
    assert "No job role could be identified" in " ".join(result["final_brief"].run_notes.warnings)


def test_an_overlong_outlook_reason_is_rejected() -> None:
    from talent_scout.models import HiringOutlook
    from talent_scout.nodes.validate import brief_errors
    from test_brief import assemble_brief, bangalore_state, draft_for, use

    use(FakeGateway([]))
    state = bangalore_state()
    brief = assemble_brief(draft_for(state), state)
    brief.hiring_outlook = HiringOutlook(label=brief.hiring_outlook.label, reason=" ".join(["word"] * 31) + ".")
    assert any("at most 30 words" in e for e in brief_errors(brief, set()))


def test_markdown_says_when_no_salary_was_disclosed() -> None:
    from talent_scout.models import MarketStats, SalaryStats
    from talent_scout.render import render_stats

    s = MarketStats(n_found=3, n_unique=3, n_relevant=3, top_employers=[], employer_concentration_top5=0.0,
                    median_age_days=None, share_posted_last_14d=None, top_titles=[],
                    salary=SalaryStats(currency="GBP", median=None, p25=None, p75=None, n_disclosed=0,
                                       disclosure_share=0.0))
    assert "- Salary: not disclosed in these postings" in render_stats(s, [], 3)


def test_run_notes_say_when_the_fallback_model_answered() -> None:
    from talent_scout.nodes.finalize import build_run_notes

    fake = FakeGateway([])
    fake.fallback_name, fake.fallback_uses = "google_genai:backup", 2
    llm.set_gateway(fake)  # type: ignore[arg-type]
    notes = build_run_notes({"counts": {}})
    assert "The fallback model google_genai:backup answered 2 request(s)." in notes.warnings


def test_budget_description_when_it_cannot_be_read() -> None:
    from talent_scout.budget import budget_check, describe

    check = budget_check("$120k", "INR", [1_000_000.0])
    assert describe(check) == ("Budget '$120k' was not compared: the budget is in dollars but salaries here "
                               "are in INR; no conversion is applied.")


def test_no_postings_to_analyse_routes_straight_to_merge() -> None:
    from talent_scout.nodes.analyze import fan_out_batches

    assert fan_out_batches({"jobs_relevant": []}) == "merge_skills"


# ---------- Adzuna client and tool ----------


def test_page_zero_is_refused_without_a_call() -> None:
    from talent_scout.tools.adzuna_client import AdzunaClient

    sent: list = []
    client = AdzunaClient("i", "k", cache_dir=None, http=httpx.Client(transport=httpx.MockTransport(
        lambda r: sent.append(r) or httpx.Response(200, json={}))))
    assert client.fetch("data analyst", "Pune", "in", page=0).error == "ERROR: page must be 1 or more" and sent == []


def test_predicted_flag_accepts_real_booleans() -> None:
    from talent_scout.tools.adzuna_client import map_results

    jobs, _ = map_results({"results": [{"id": "1", "title": "Data Analyst", "salary_is_predicted": True}]})
    assert jobs[0].salary_is_predicted is True


def test_the_shared_client_is_built_from_settings_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from talent_scout.tools import adzuna_tool

    settings = config.load_settings({"ADZUNA_APP_ID": "i", "ADZUNA_APP_KEY": "k", "LLM_MODEL": "google_genai:m",
                                     "GOOGLE_API_KEY": "g", "MAX_ADZUNA_CALLS_PER_RUN": "7"})
    monkeypatch.setattr(config, "load_settings", lambda env=None: settings)
    monkeypatch.setattr(adzuna_tool, "_client", None)
    client = adzuna_tool.get_client()
    assert adzuna_tool.get_client() is client and adzuna_tool.calls_used() == 0
    adzuna_tool.close_client()
    assert adzuna_tool._client is None


def test_an_employers_insight_cites_postings_from_the_top_employer() -> None:
    from talent_scout.models import InsightDraft
    from talent_scout.stats import normalise_company, top_employers
    from test_brief import assemble_brief, bangalore_state, draft_for, use

    use(FakeGateway([]))
    state = bangalore_state()
    top = top_employers(state["jobs_relevant"])[0][0][0]
    draft = draft_for(state)
    draft = draft.model_copy(update={"insights": [*draft.insights, InsightDraft(
        statement=f"{top} posts the most roles.", metric_ref="employers")]})
    brief = assemble_brief(draft, state)
    cited = {j.id: j for j in state["jobs_relevant"]}
    ids = brief.insights[-1].evidence_ids
    assert ids and all(normalise_company(cited[i].company) == normalise_company(top) for i in ids)
