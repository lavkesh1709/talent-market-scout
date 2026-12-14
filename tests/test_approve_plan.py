"""Extra A: the plan-approval pause. Fakes only, no network."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

import run as cli
from fakes import FakeGateway, fixture_client, intake_result, tool_call
from talent_scout import llm
from talent_scout.graph import build_graph
from talent_scout.models import SearchPlan
from talent_scout.nodes.approve import APPROVED, apply_plan_edits, clean_titles
from talent_scout.tools import adzuna_tool

PLAN = SearchPlan(title_variants=["data analyst", "business data analyst"], where="Bangalore", country_code="in",
                  max_days_old=30)


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)  # type: ignore[arg-type]


# ---------- pure edit rules ----------


@pytest.mark.parametrize("reply", [APPROVED, None, "", {}, {"titles": "", "where": "Bangalore", "max_days_old": 30}])
def test_no_real_change_means_approved(reply: object) -> None:
    assert apply_plan_edits(PLAN, reply) == (PLAN, [])


def test_edits_are_applied_by_code_exactly() -> None:
    plan, changes = apply_plan_edits(PLAN, {"titles": "BI Analyst,  data analyst , bi analyst", "where": "",
                                            "max_days_old": 0})
    assert plan.title_variants == ["bi analyst", "data analyst"]
    assert plan.where == "" and plan.max_days_old is None and plan.country_code == "in"
    assert changes == ["titles bi analyst, data analyst", "whole country", "no date limit"]


def test_invalid_edits_keep_the_planned_values() -> None:
    plan, changes = apply_plan_edits(PLAN, {"titles": " , ", "max_days_old": -5, "country": "us"})
    assert plan == PLAN and changes == []  # the country is never editable here


def test_titles_are_capped_at_five() -> None:
    assert len(clean_titles([f"title {n}" for n in range(8)])) == 5


# ---------- the pause in the graph ----------


def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outputs: list | None = None) -> tuple[FakeGateway, list]:
    client, sent = fixture_client(tmp_path)
    monkeypatch.setattr(adzuna_tool, "_client", client)
    fake = FakeGateway(outputs or [intake_result()], tool_replies=[tool_call("data analyst")])
    llm.set_gateway(fake)  # type: ignore[arg-type]
    return fake, sent


def test_graph_pauses_for_the_plan_before_any_adzuna_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           outputs_in_tmp: Path) -> None:
    _, sent = setup(tmp_path, monkeypatch)
    graph, cfg = build_graph(review_plan=True), {"configurable": {"thread_id": "plan-1"}}

    paused = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    payload = paused["__interrupt__"][0].value
    assert payload["plan"]["titles"][0] == "data analyst" and payload["plan"]["country"] == "in"
    assert sent == []  # nothing fetched before approval

    result = graph.invoke(Command(resume=APPROVED), cfg)
    assert result["final_brief"].status == "ok" and len(sent) == 1
    assert [qa.answer for qa in result["final_brief"].run_notes.questions_asked] == ["approved"]


def test_an_edited_plan_is_the_one_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            outputs_in_tmp: Path) -> None:
    fake, _ = setup(tmp_path, monkeypatch)
    graph, cfg = build_graph(review_plan=True), {"configurable": {"thread_id": "plan-2"}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)

    result = graph.invoke(Command(resume={"titles": "data analyst, bi analyst", "max_days_old": 90}), cfg)

    assert result["search_plan"].title_variants == ["data analyst", "bi analyst"]
    assert result["search_plan"].max_days_old == 90
    last_human = [m for m in fake.tool_prompts[0] if isinstance(m, HumanMessage)][-1].content
    assert last_human.startswith("The user edited the search plan") and '"bi analyst"' in last_human
    assert result["clarifications"][-1].answer == "edited: titles data analyst, bi analyst; last 90 days"


def test_clarifying_questions_and_plan_review_share_one_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               outputs_in_tmp: Path) -> None:
    unclear = intake_result(role="Analyst", clear=False, questions=["Which analyst?"])
    setup(tmp_path, monkeypatch, outputs=[unclear, intake_result()])
    graph, cfg = build_graph(review_plan=True), {"configurable": {"thread_id": "plan-3"}}

    first = graph.invoke({"raw_request": "Analyst, Bangalore"}, cfg)
    assert "questions" in first["__interrupt__"][0].value
    second = graph.invoke(Command(resume="data analyst"), cfg)
    assert "plan" in second["__interrupt__"][0].value
    result = graph.invoke(Command(resume=APPROVED), cfg)
    assert [qa.answer for qa in result["final_brief"].run_notes.questions_asked] == ["data analyst", "approved"]


# ---------- the CLI side ----------


def test_cli_review_turns_typed_answers_into_edits(monkeypatch: pytest.MonkeyPatch) -> None:
    typed = iter(["e", "data analyst, bi analyst", "-", "0"])
    monkeypatch.setattr(cli, "read_line", lambda prompt: next(typed))
    plan = {"titles": ["data analyst"], "where": "Bangalore", "country": "in", "max_days_old": 30}
    assert cli.review_plan(plan) == {"titles": "data analyst, bi analyst", "where": "", "max_days_old": 0}


def test_cli_enter_approves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "read_line", lambda prompt: "")
    assert cli.review_plan({"titles": ["x"], "where": "", "country": "gb", "max_days_old": None}) == APPROVED


def test_cli_edit_with_no_changes_still_approves(monkeypatch: pytest.MonkeyPatch) -> None:
    typed = iter(["e", "", "", ""])
    monkeypatch.setattr(cli, "read_line", lambda prompt: next(typed))
    assert cli.review_plan({"titles": ["x"], "where": "", "country": "gb", "max_days_old": 30}) == APPROVED
