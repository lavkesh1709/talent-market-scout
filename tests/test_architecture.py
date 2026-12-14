"""Architecture tests: the graph's wiring, the checkpointer at every pause, resume semantics, the
parallel Send branches inside a full run, and every failure path ending in a brief or a clear message.

The rest of the suite tests each node; these test how the pieces fit together. Fakes only, no network.
"""

import contextlib
import io
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.types import Command

from fakes import FakeGateway, fixture_client, intake_result, tool_call
from talent_scout import llm
from talent_scout.graph import build_graph, make_checkpointer
from talent_scout.llm import LLMError
from talent_scout.tools import adzuna_tool

QUESTIONS = ["Which kind of engineer, e.g. software or civil?", "Whole of Texas or one city?"]


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)


@pytest.fixture
def adzuna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    """The real Adzuna client replaying fixtures; returns the HTTP requests it sent."""
    client, sent = fixture_client(tmp_path)
    monkeypatch.setattr(adzuna_tool, "_client", client)
    return sent


def use(fake: FakeGateway) -> FakeGateway:
    llm.set_gateway(fake)  # type: ignore[arg-type]
    return fake


def thread(name: str) -> dict:
    return {"configurable": {"thread_id": name}}


def quietly(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def unclear_then_clear() -> list:
    return [intake_result(role="Engineer", location="Texas", country="us", clear=False, questions=QUESTIONS,
                          scope="region"),
            intake_result()]


# ---------- 1. wiring: the graph is exactly the designed graph ----------


def edges(review_plan: bool) -> set[tuple[str, str, bool]]:
    g = build_graph(review_plan=review_plan).get_graph()
    return {(e.source, e.target, e.conditional) for e in g.edges}


def test_the_nodes_are_exactly_the_designed_ones() -> None:
    nodes = set(build_graph(review_plan=True).get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {
        "intake", "ask_user", "plan_search", "approve_plan", "agent_fetch", "execute_tools", "dedupe",
        "filter_relevance", "broaden_search", "compute_stats", "analyze_batch", "merge_skills",
        "synthesize_brief", "validate_brief", "finalize", "finalize_no_data",
    }
    assert "approve_plan" not in build_graph(review_plan=False).get_graph().nodes  # Extra A is optional


def test_every_decision_is_a_conditional_edge() -> None:
    conditional = {(s, t) for s, t, c in edges(review_plan=True) if c}
    assert conditional == {
        ("intake", "ask_user"), ("intake", "plan_search"), ("intake", "finalize_no_data"),           # clarify?
        ("agent_fetch", "execute_tools"), ("agent_fetch", "dedupe"),                                  # more tools?
        ("filter_relevance", "broaden_search"), ("filter_relevance", "compute_stats"),                # enough?
        ("filter_relevance", "finalize_no_data"),
        ("compute_stats", "analyze_batch"), ("compute_stats", "merge_skills"),                        # Send fan-out
        ("validate_brief", "synthesize_brief"), ("validate_brief", "finalize"),                       # retry brief?
    }


def test_every_loop_goes_through_a_visible_edge() -> None:
    plain = {(s, t) for s, t, c in edges(review_plan=True) if not c}
    for loop_back in [("ask_user", "intake"), ("execute_tools", "agent_fetch"), ("broaden_search", "agent_fetch"),
                      ("analyze_batch", "merge_skills"), ("plan_search", "approve_plan")]:
        assert loop_back in plain


def test_every_node_can_reach_the_end() -> None:
    graph_edges = edges(review_plan=True)
    for start in {s for s, _, _ in graph_edges} - {"__start__"}:
        seen, queue = {start}, deque([start])
        while queue:
            node = queue.popleft()
            for s, t, _ in graph_edges:
                if s == node and t not in seen:
                    seen.add(t)
                    queue.append(t)
        assert "__end__" in seen, f"{start} cannot reach the end"


# ---------- 2. pauses: what the checkpointer holds, and what resuming does ----------


def test_at_the_pause_the_state_is_saved_and_nothing_after_it_has_run(adzuna: list) -> None:
    fake = use(FakeGateway(unclear_then_clear()))
    graph = build_graph(review_plan=True)
    quietly(graph.invoke, {"raw_request": "Engineer, Texas"}, thread("a1"))

    snapshot = graph.get_state(thread("a1"))
    assert snapshot.next == ("ask_user",)
    assert snapshot.tasks[0].interrupts[0].value == {"questions": QUESTIONS, "round": 1}
    assert snapshot.values["raw_request"] == "Engineer, Texas" and snapshot.values["pending_questions"] == QUESTIONS
    assert fake.plan_calls == 0 and adzuna == [] and not snapshot.values.get("jobs_raw")  # nothing ran past the pause


def test_resuming_does_not_run_earlier_steps_again(adzuna: list, outputs_in_tmp: Path) -> None:
    fake = use(FakeGateway(unclear_then_clear(), tool_replies=[tool_call("data analyst")]))
    graph = build_graph()
    quietly(graph.invoke, {"raw_request": "Engineer, Texas"}, thread("a2"))
    assert fake.calls == 1
    result = quietly(graph.invoke, Command(resume=["software", "Austin"]), thread("a2"))
    # Exactly 2 intake calls: round 1 before the pause, round 2 after it. ask_user re-ran on resume,
    # but interrupt() is its first line, so nothing before it was repeated.
    assert fake.calls == 2 and result["final_brief"].status == "ok"
    assert [qa.answer for qa in result["clarifications"]] == ["software", "Austin"]


def test_a_rebuilt_graph_resumes_a_paused_thread_from_the_same_checkpointer(adzuna: list, outputs_in_tmp: Path) -> None:
    # The web UI rebuilds objects on every click; what must survive is the checkpointer and the thread_id.
    saver = make_checkpointer()
    use(FakeGateway(unclear_then_clear(), tool_replies=[tool_call("data analyst")]))
    quietly(build_graph(checkpointer=saver).invoke, {"raw_request": "Engineer, Texas"}, thread("a3"))
    result = quietly(build_graph(checkpointer=saver).invoke, Command(resume=["software", "Austin"]), thread("a3"))
    assert result["final_brief"].status == "ok"


def test_a_different_checkpointer_does_not_know_the_thread() -> None:
    use(FakeGateway(unclear_then_clear()))
    quietly(build_graph().invoke, {"raw_request": "Engineer, Texas"}, thread("a4"))
    assert build_graph().get_state(thread("a4")).next == ()  # a fresh MemorySaver: no such paused run


def test_resuming_a_finished_run_changes_nothing(adzuna: list, outputs_in_tmp: Path) -> None:
    fake = use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")]))
    graph = build_graph()
    done = quietly(graph.invoke, {"raw_request": "Data Analyst, Bangalore"}, thread("a5"))
    calls = (fake.calls, fake.skill_calls, len(fake.brief_prompts), len(adzuna))
    again = quietly(graph.invoke, Command(resume="late answer"), thread("a5"))
    assert again["final_brief"] == done["final_brief"]
    assert (fake.calls, fake.skill_calls, len(fake.brief_prompts), len(adzuna)) == calls  # no LLM or Adzuna call


def test_both_pauses_in_order_on_one_thread(adzuna: list, outputs_in_tmp: Path) -> None:
    use(FakeGateway(unclear_then_clear(), tool_replies=[tool_call("data analyst")]))
    graph = build_graph(review_plan=True)
    first = quietly(graph.invoke, {"raw_request": "Engineer, Texas"}, thread("a6"))
    assert "questions" in first["__interrupt__"][0].value
    second = quietly(graph.invoke, Command(resume=["software", "Austin"]), thread("a6"))
    assert "plan" in second["__interrupt__"][0].value and adzuna == []  # the plan pause comes before any fetch
    final = quietly(graph.invoke, Command(resume="approved"), thread("a6"))
    assert final["final_brief"].status == "ok" and len(adzuna) == 1
    assert [qa.answer for qa in final["clarifications"]] == ["software", "Austin", "approved"]


def test_history_has_one_checkpoint_per_step_and_replays_the_path() -> None:
    use(FakeGateway(unclear_then_clear()))
    graph = build_graph()
    quietly(graph.invoke, {"raw_request": "Engineer, Texas"}, thread("a7"))
    path = [s.next for s in reversed(list(graph.get_state_history(thread("a7"))))]
    assert path[:3] == [("__start__",), ("intake",), ("ask_user",)]


# ---------- 3. parallel Send branches inside a full run ----------


def test_a_full_run_fans_out_one_branch_per_batch(adzuna: list, outputs_in_tmp: Path) -> None:
    fake = use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")], skills=lambda t: ["SQL"]))
    graph = build_graph()
    result = quietly(graph.invoke, {"raw_request": "Data Analyst, Bangalore"}, thread("s1"))
    n = result["counts"]["relevant"]
    batches = -(-n // 25)
    assert fake.skill_calls == batches and result["counts"]["skills_analysed"] == n
    parallel = [s.next for s in graph.get_state_history(thread("s1")) if "analyze_batch" in s.next]
    assert parallel == [("analyze_batch",) * batches]  # all branches scheduled in one step
    assert result["final_brief"].skill_counts[0].skill == "SQL" and result["final_brief"].skill_counts[0].count == n


def test_a_failing_branch_is_skipped_and_reported_while_the_others_count(adzuna: list, outputs_in_tmp: Path) -> None:
    def skills(text: str) -> list[str]:
        if "FAILS" in text:
            raise LLMError("The model did not return a valid BatchSkills.")
        return ["SQL"]

    fake = use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")], skills=skills))
    # Mark the first posting, so the whole of batch 1 fails twice (first try and retry).
    original = adzuna_tool._client.fetch

    def fetch_with_marker(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.jobs:
            result.jobs[0].description = "FAILS " + (result.jobs[0].description or "")
        return result

    adzuna_tool._client.fetch = fetch_with_marker  # type: ignore[method-assign]
    result = quietly(build_graph().invoke, {"raw_request": "Data Analyst, Bangalore"}, thread("s2"))
    brief = result["final_brief"]
    assert result["batches_failed"] == 1 and brief.run_notes.batches_failed == 1
    assert result["counts"]["skills_analysed"] == result["counts"]["relevant"] - 25
    assert any("failed twice and was skipped (25 postings)" in w for w in brief.run_notes.warnings)
    assert "- Analysis batches skipped: 1" in result["markdown"]
    assert fake.skill_calls == 1 + 2  # batch 2 once; batch 1 twice


def test_when_every_branch_fails_the_brief_still_ships_without_skills(adzuna: list, outputs_in_tmp: Path) -> None:
    def skills(text: str) -> list[str]:
        raise LLMError("The model did not return a valid BatchSkills.")

    use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")], skills=skills))
    result = quietly(build_graph().invoke, {"raw_request": "Data Analyst, Bangalore"}, thread("s3"))
    brief = result["final_brief"]
    assert brief.status == "ok" and brief.skill_counts == [] and brief.recommendations.top_skills == []
    assert result["counts"]["skills_analysed"] == 0 and result["batches_failed"] == 2


# ---------- 4. every failure path ends in a brief or a clear message ----------


def test_adzuna_down_ends_in_a_saved_no_data_brief(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   outputs_in_tmp: Path) -> None:
    import httpx

    from talent_scout.tools.adzuna_client import AdzunaClient

    from tenacity import wait_none

    down = AdzunaClient("id", "key", cache_dir=None, wait=wait_none(),
                        http=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503))))
    monkeypatch.setattr(adzuna_tool, "_client", down)
    use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")]))
    result = quietly(build_graph().invoke, {"raw_request": "Data Analyst, Bangalore"}, thread("f1"))
    assert result["final_brief"].status == "insufficient_data"
    assert (outputs_in_tmp / "f1" / "brief.json").exists() and "unavailable" in result["final_brief"].summary


def test_an_llm_failure_mid_run_gives_the_cli_a_clear_message(monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture) -> None:
    import run as cli
    from talent_scout import config

    class Broken(FakeGateway):
        def call_structured(self, schema, messages):  # type: ignore[override]
            raise LLMError("LLM quota exhausted. Wait and try again, or set LLM_MODEL to another model.")

    settings = config.load_settings({"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "LLM_MODEL": "google_genai:x",
                                     "GOOGLE_API_KEY": "g"})
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "gateway_from_settings", lambda s: Broken([]))
    code = cli.main(["Data", "Analyst,", "Bangalore"])
    out = capsys.readouterr()
    assert code != 0 and "LLM quota exhausted" in (out.out + out.err) and "Traceback" not in (out.out + out.err)


# ---------- consistency: the same input gives the same brief every time ----------

def test_the_same_request_gives_the_same_brief_every_time(adzuna: list, outputs_in_tmp: Path) -> None:
    """Parallel branches finish in any order; reducers and code-only stats must not care."""
    briefs = []
    for run in range(3):
        use(FakeGateway([intake_result()], tool_replies=[tool_call("data analyst")],
                        skills=lambda text: ["SQL", "Excel"] if "| 1" in text else ["SQL"]))
        result = quietly(build_graph().invoke, {"raw_request": "Data Analyst, Bangalore"}, thread(f"same{run}"))
        briefs.append(result["final_brief"].model_dump(mode="json"))
    assert briefs[0] == briefs[1] == briefs[2]
