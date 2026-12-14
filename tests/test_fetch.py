"""M4: planning rules, route_after_agent, execute_tools, and the fetch loop in the real graph.

The LLM is scripted and Adzuna is replayed from fixtures through the real AdzunaClient,
so no network and no quota are used.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fakes import FakeGateway, fixture_client, intake_result, tool_call
from talent_scout import config, llm
from talent_scout.graph import build_graph
from talent_scout.models import HiringRequest, Job, SearchPlan
from talent_scout.nodes.fetch import execute_tools
from talent_scout.nodes.plan import apply_plan_rules, fetch_start_message
from talent_scout.routing import route_after_agent
from talent_scout.tools import adzuna_tool


@pytest.fixture
def adzuna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    client, sent = fixture_client(tmp_path)
    monkeypatch.setattr(adzuna_tool, "_client", client)
    return sent


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)


# ---- apply_plan_rules ----


def test_plan_rules_clean_titles_and_force_code_owned_fields() -> None:
    plan = SearchPlan(title_variants=["Business  Data Analyst", "data analyst", "BUSINESS DATA ANALYST", "a", "b", "c", "d"],
                      where=" Bangalore ", country_code="IN", max_days_old=0, target_postings=5000)
    request = HiringRequest(role="Data Analyst", country_code="in", location_scope="city")
    out = apply_plan_rules(plan, request)
    assert out.title_variants == ["business data analyst", "data analyst", "a", "b", "c"]
    assert out.where == "Bangalore" and out.country_code == "in"
    assert out.max_days_old == config.DEFAULT_MAX_DAYS_OLD and out.target_postings == config.TARGET_POSTINGS


def test_plan_rules_always_include_the_users_role_first_if_missing() -> None:
    plan = SearchPlan(title_variants=["reporting analyst"], where="Pune", country_code="in")
    out = apply_plan_rules(plan, HiringRequest(role="Data Analyst", country_code="in"))
    assert out.title_variants == ["data analyst", "reporting analyst"]


def test_country_scope_searches_the_whole_country() -> None:
    plan = SearchPlan(title_variants=["nurse"], where="India", country_code="in")
    out = apply_plan_rules(plan, HiringRequest(role="Nurse", country_code="in", location_scope="country"))
    assert out.where == ""


def test_fetch_start_message_lists_the_plan() -> None:
    text = fetch_start_message(SearchPlan(title_variants=["data analyst", "bi analyst"], where="Pune", country_code="in"))
    assert '"data analyst", "bi analyst"' in text and 'country: "in"' in text and "target postings: 100" in text


# ---- route_after_agent ----


def test_route_after_agent() -> None:
    calls = tool_call("data analyst")
    assert route_after_agent({"messages": [calls], "tool_call_count": 0}) == "execute_tools"
    assert route_after_agent({"messages": [calls], "tool_call_count": config.MAX_TOOL_CALLS_PER_ROUND}) == "dedupe"
    assert route_after_agent({"messages": [AIMessage("done")], "tool_call_count": 1}) == "dedupe"
    assert route_after_agent({"messages": []}) == "dedupe"


# ---- execute_tools ----


def test_execute_tools_puts_postings_in_state_and_summaries_in_messages(adzuna: list) -> None:
    out = execute_tools({"messages": [tool_call("data analyst")], "tool_call_count": 0, "jobs_raw": []})
    assert len(out["jobs_raw"]) == 50 and all(isinstance(j, Job) for j in out["jobs_raw"])
    [reply] = out["messages"]
    assert isinstance(reply, ToolMessage) and reply.tool_call_id == "c1"
    assert "50 postings of 198 total matches" in reply.content and "50 new" in reply.content
    assert "50 unique postings collected so far" in reply.content
    assert len(reply.content) < 250  # a summary, never posting text
    assert out["tool_call_count"] == 1


def test_market_total_is_adzunas_count_before_broadening_only(adzuna: list) -> None:
    # The outlook uses Adzuna's total matching ads (198 in this fixture), not the 50 postings we fetched.
    out = execute_tools({"messages": [tool_call("data analyst")], "tool_call_count": 0, "jobs_raw": []})
    assert out["market_total"] == 198
    kept = execute_tools({"messages": [tool_call("data analyst", call_id="c2")], "tool_call_count": 1,
                          "jobs_raw": [], "market_total": 500})
    assert kept["market_total"] == 500  # the largest search counts
    # After broadening the search covers a wider market, so its count is not this market's size.
    widened = execute_tools({"messages": [tool_call("data analyst", call_id="c3")], "tool_call_count": 0,
                             "jobs_raw": [], "broaden_count": 1})
    assert "market_total" not in widened


def test_already_seen_postings_are_not_added_again(adzuna: list) -> None:
    first = execute_tools({"messages": [tool_call("data analyst")], "tool_call_count": 0, "jobs_raw": []})
    again = execute_tools({"messages": [tool_call("data analyst", call_id="c2")], "tool_call_count": 1,
                           "jobs_raw": first["jobs_raw"]})
    assert again["jobs_raw"] == [] and "0 new" in again["messages"][0].content
    assert "(cached)" in again["messages"][0].content and len(adzuna) == 1  # second call served from cache


def test_tool_errors_go_to_messages_and_errors(adzuna: list) -> None:
    out = execute_tools({"messages": [tool_call("data analyst", country="ng")], "tool_call_count": 0, "jobs_raw": []})
    assert out["messages"][0].content.startswith("ERROR: country 'ng' is not supported")
    assert out["errors"] and out["jobs_raw"] == [] and adzuna == []


def test_bad_arguments_and_unknown_tools_get_error_replies(adzuna: list) -> None:
    bad = AIMessage("", tool_calls=[
        {"name": "search_jobs", "args": {"where": "Pune"}, "id": "a", "type": "tool_call"},
        {"name": "send_email", "args": {}, "id": "b", "type": "tool_call"},
    ])
    out = execute_tools({"messages": [bad], "tool_call_count": 0, "jobs_raw": []})
    assert [m.tool_call_id for m in out["messages"]] == ["a", "b"]
    assert "invalid arguments" in out["messages"][0].content and "unknown tool" in out["messages"][1].content


def test_every_tool_call_gets_a_reply_even_past_the_limit(adzuna: list) -> None:
    many = AIMessage("", tool_calls=[
        {"name": "search_jobs", "args": {"what": "data analyst", "where": "Bangalore", "country": "in", "page": p},
         "id": f"p{p}", "type": "tool_call"} for p in (1, 2, 3)
    ])
    limit = config.MAX_TOOL_CALLS_PER_ROUND
    out = execute_tools({"messages": [many], "tool_call_count": limit - 1, "jobs_raw": []})
    assert len(out["messages"]) == 3 and out["tool_call_count"] == limit
    assert all("limit" in m.content for m in out["messages"][1:])
    assert len(adzuna) == 1


# ---- the fetch loop in the real graph ----


def run_graph(gateway: FakeGateway) -> dict:
    llm.set_gateway(gateway)  # type: ignore[arg-type]
    return build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "m4"}})


def test_model_chosen_calls_fetch_postings_and_messages_hold_only_summaries(adzuna: list) -> None:
    fake = FakeGateway(
        [intake_result()],
        plan=SearchPlan(title_variants=["data analyst", "bi analyst"], where="Bangalore", country_code="in"),
        tool_replies=[tool_call("data analyst", page=1), tool_call("data analyst", page=2, call_id="c2"),
                      AIMessage("Collected 100 postings.")],
    )
    result = run_graph(fake)

    assert len(result["jobs_raw"]) == 100 and len({j.id for j in result["jobs_raw"]}) == 100
    assert result["tool_call_count"] == 2 and len(adzuna) == 2
    messages = result["messages"]
    assert isinstance(messages[0], HumanMessage) and "Search plan" in messages[0].content
    assert [type(m).__name__ for m in messages] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage",
                                                    "ToolMessage", "AIMessage"]
    # No posting text anywhere in the conversation, even though 100 postings were fetched.
    snippet = result["jobs_raw"][0].description[:60]
    assert all(snippet not in str(m.content) for m in messages)
    # The model saw the running total before deciding to stop.
    assert "100 unique postings collected so far" in fake.tool_prompts[-1][-1].content


def test_a_model_that_never_stops_is_cut_off_at_the_tool_call_limit(adzuna: list) -> None:
    endless = [tool_call("data analyst", page=p, call_id=f"c{p}") for p in range(1, 20)]
    fake = FakeGateway([intake_result()], tool_replies=endless)
    result = run_graph(fake)
    assert result["tool_call_count"] == config.MAX_TOOL_CALLS_PER_ROUND
    assert len(fake.tool_prompts) == config.MAX_TOOL_CALLS_PER_ROUND + 1  # loop exits on the 7th decision
    assert len(result["jobs_raw"]) == 100  # pages 3+ are empty in the fixtures


def test_adzuna_call_cap_stops_live_calls_and_tells_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, sent = fixture_client(tmp_path, max_calls=1)
    monkeypatch.setattr(adzuna_tool, "_client", client)
    fake = FakeGateway([intake_result()], tool_replies=[tool_call("data analyst"), tool_call("data analyst", page=2, call_id="c2"),
                                                        AIMessage("Stopping.")])
    result = run_graph(fake)
    assert len(sent) == 1 and len(result["jobs_raw"]) == 50
    assert any("call limit for this run reached" in e for e in result["errors"])
