"""State shape, comments, and reducer behaviour inside a real (tiny) LangGraph graph."""

import re
from pathlib import Path
from typing import get_type_hints

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from talent_scout import state as state_module
from talent_scout.models import QA, Job
from talent_scout.state import State

EXPECTED_FIELDS = {
    "raw_request", "request", "clarifications", "pending_questions", "clarify_rounds", "is_clear", "assumptions",
    "search_plan", "broaden_count", "broaden_level", "broaden_log", "messages", "tool_call_count",
    "jobs_raw", "jobs_unique", "jobs_relevant", "counts", "market_total",
    "stats", "skill_findings", "batches_failed", "skills_analysed",
    "brief_draft", "brief", "validation_errors", "attempts",
    "errors", "final_brief", "markdown",
}


def test_state_has_exactly_the_designed_fields() -> None:
    # Guards DESIGN.md 4.1: no field is added or dropped without updating the design.
    assert set(get_type_hints(State)) == EXPECTED_FIELDS


def test_every_state_field_has_a_comment() -> None:
    lines = Path(state_module.__file__).read_text(encoding="utf-8").splitlines()
    field_line = re.compile(r"^    (\w+): ")
    uncommented = [
        match.group(1)
        for i, line in enumerate(lines)
        if (match := field_line.match(line)) and not lines[i - 1].strip().startswith("#")
    ]
    assert uncommented == []


def job(job_id: str) -> Job:
    return Job(id=job_id, title="Data Analyst")


def test_reducers_append_and_plain_fields_replace() -> None:
    # Two nodes each return a partial update, as real nodes will.
    def first(_: State) -> dict:
        return {"jobs_raw": [job("1")], "errors": ["e1"], "clarify_rounds": 1,
                "clarifications": [QA(question="Which engineering?", answer="software")],
                "messages": [HumanMessage("plan")]}

    def second(_: State) -> dict:
        return {"jobs_raw": [job("2")], "errors": ["e2"], "clarify_rounds": 2, "messages": [AIMessage("ok")]}

    builder = StateGraph(State)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)

    out = builder.compile().invoke({"raw_request": "Data Analyst, Bangalore", "jobs_raw": [job("0")]})

    assert [j.id for j in out["jobs_raw"]] == ["0", "1", "2"]  # add: appended across nodes
    assert out["errors"] == ["e1", "e2"]
    assert len(out["clarifications"]) == 1
    assert [m.content for m in out["messages"]] == ["plan", "ok"]  # add_messages: appended
    assert out["clarify_rounds"] == 2  # no reducer: last write wins
    assert out["raw_request"] == "Data Analyst, Bangalore"
