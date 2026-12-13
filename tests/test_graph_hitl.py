"""Human-in-the-loop through the real compiled graph and checkpointer, with a fake LLM.

Proves the M3 'done when': a clear request skips the pause; an ambiguous one pauses,
accepts an answer and resumes on the same thread; vague answers stop after 2 rounds.
"""

from collections.abc import Iterator

import pytest
from langgraph.types import Command

from fakes import FakeGateway, intake_result
from talent_scout import llm
from talent_scout.graph import build_graph

ENGINEER_QUESTIONS = ["Which kind of engineer, e.g. software or civil?", "Whole of Texas or one city?"]


@pytest.fixture(autouse=True)
def reset_gateway() -> Iterator[None]:
    yield
    llm.set_gateway(None)


def use(outputs: list) -> FakeGateway:
    fake = FakeGateway(outputs)
    llm.set_gateway(fake)  # type: ignore[arg-type]
    return fake


def thread(name: str) -> dict:
    return {"configurable": {"thread_id": name}}


def test_clear_request_skips_the_pause() -> None:
    fake = use([intake_result(assumptions=["Searched the last 30 days"])])
    result = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, thread("t1"))
    assert "__interrupt__" not in result
    assert result["request"].country_code == "in"
    assert result["assumptions"] == ["Searched the last 30 days"]
    assert fake.calls == 1


def test_ambiguous_request_pauses_and_resumes_on_the_same_thread() -> None:
    fake = use([
        intake_result(role="Engineer", location="Texas", country="us", clear=False,
                      questions=ENGINEER_QUESTIONS, scope="region"),
        intake_result(role="Software Engineer", location="Austin", country="us"),
    ])
    graph = build_graph()

    paused = graph.invoke({"raw_request": "Engineer, Texas"}, thread("t2"))
    payload = paused["__interrupt__"][0].value
    assert payload == {"questions": ENGINEER_QUESTIONS, "round": 1}
    assert graph.get_state(thread("t2")).next == ("ask_user",)  # checkpoint saved at the pause

    result = graph.invoke(Command(resume=["software", "Austin"]), thread("t2"))

    assert "__interrupt__" not in result
    assert result["request"].role == "Software Engineer"
    assert [qa.answer for qa in result["clarifications"]] == ["software", "Austin"]
    assert result["clarify_rounds"] == 1
    # intake re-ran with the answers in its prompt
    assert "A: software" in fake.prompts[1][1].content and fake.calls == 2


def test_vague_answers_stop_after_two_rounds() -> None:
    unclear = intake_result(role="Engineer", location="Texas", country="us", clear=False, questions=["Which engineer?"])
    final = intake_result(role="Software Engineer", location="Texas", country="us", clear=True,
                          assumptions=["Interpreted 'Engineer' as Software Engineer"])
    fake = use([unclear, unclear, final])
    graph = build_graph()

    first = graph.invoke({"raw_request": "Engineer, Texas"}, thread("t3"))
    second = graph.invoke(Command(resume=["idk"]), thread("t3"))
    assert second["__interrupt__"][0].value["round"] == 2
    result = graph.invoke(Command(resume=[""]), thread("t3"))

    assert "__interrupt__" in first and "__interrupt__" not in result
    assert result["clarify_rounds"] == 2
    assert "Do NOT ask" in fake.prompts[2][0].content  # final round told to apply defaults
    assert result["assumptions"] == ["Interpreted 'Engineer' as Software Engineer"]  # recorded once
    assert fake.calls == 3


def test_model_still_unclear_after_two_rounds_is_forced_clear_by_code() -> None:
    unclear = intake_result(role="Engineer", location="Texas", country="us", clear=False, questions=["Which?"])
    use([unclear, unclear, unclear])
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Texas"}, thread("t4"))
    graph.invoke(Command(resume="idk"), thread("t4"))
    result = graph.invoke(Command(resume="any"), thread("t4"))
    assert "__interrupt__" not in result and result["is_clear"] is True


def test_unsupported_country_ends_cleanly_after_asking() -> None:
    lagos = intake_result(role="Data Analyst", location="Lagos", country="ng", clear=False, questions=["Which country?"])
    use([lagos, lagos, lagos])
    graph = build_graph()
    paused = graph.invoke({"raw_request": "Data Analyst, Lagos"}, thread("t5"))
    assert "not available" in paused["__interrupt__"][0].value["questions"][0]
    graph.invoke(Command(resume="Lagos"), thread("t5"))
    result = graph.invoke(Command(resume="Nigeria only"), thread("t5"))
    assert "__interrupt__" not in result
    assert any("Adzuna covers only" in e for e in result["errors"])
    assert result["final_brief"].status == "insufficient_data"
    assert result["final_brief"].summary.startswith("No search was run")


def test_threads_are_independent() -> None:
    use([
        intake_result(role="Engineer", clear=False, questions=["Which engineer?"]),
        intake_result(),
    ])
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Bangalore"}, thread("paused"))
    other = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, thread("other"))
    assert "__interrupt__" not in other
    assert graph.get_state(thread("paused")).next == ("ask_user",)


def test_resume_restores_our_models_without_unsafe_type_warnings() -> None:
    import warnings

    use([intake_result(role="Engineer", clear=False, questions=["Which engineer?"]), intake_result()])
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Bangalore"}, thread("serde"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = graph.invoke(Command(resume="software"), thread("serde"))
    assert result["request"].role == "Data Analyst"
    assert not [w for w in caught if "unregistered type" in str(w.message)]
