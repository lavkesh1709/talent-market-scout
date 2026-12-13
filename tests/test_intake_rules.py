"""Code-enforced intake rules, routing after intake, and answer pairing. No LLM."""

from fakes import intake_result
from talent_scout.models import QA, HiringRequest
from talent_scout.nodes.clarify import pair_answers
from talent_scout.nodes.intake import apply_intake_rules, build_messages
from talent_scout.routing import route_after_intake

# ---- apply_intake_rules ----


def test_clear_request_has_no_questions() -> None:
    out = apply_intake_rules(intake_result(questions=["stray question?"]), final_round=False)
    assert out.is_clear and out.questions == []


def test_country_code_is_normalised() -> None:
    out = apply_intake_rules(intake_result(country=" UK "), final_round=False)
    assert out.request.country_code == "gb" and out.is_clear


def test_questions_are_trimmed_deduped_and_capped_at_three() -> None:
    qs = ["Which city?", "which city?", " ", "Q2?", "Q3?", "Q4?"]
    out = apply_intake_rules(intake_result(clear=False, questions=qs), final_round=False)
    assert out.questions == ["Which city?", "Q2?", "Q3?"]


def test_model_says_clear_but_role_missing_is_not_clear() -> None:
    out = apply_intake_rules(intake_result(role=None, clear=True), final_round=False)
    assert not out.is_clear and len(out.questions) == 1


def test_unclear_without_questions_gets_a_fallback_question() -> None:
    out = apply_intake_rules(intake_result(clear=False, questions=[]), final_round=False)
    assert not out.is_clear and "job role" in out.questions[0]


def test_unsupported_country_triggers_a_question_first() -> None:
    out = apply_intake_rules(
        intake_result(location="Lagos", country="ng", clear=True, questions=["Which seniority?"]), final_round=False
    )
    assert not out.is_clear
    assert "Lagos" in out.questions[0] and "not available" in out.questions[0]


def test_final_round_never_asks_again() -> None:
    out = apply_intake_rules(intake_result(clear=False, questions=["More?"]), final_round=True)
    assert out.is_clear and out.questions == []


def test_final_round_prompt_adds_the_no_more_questions_instruction() -> None:
    qa = [QA(question="Which engineer?", answer="idk")]
    normal = build_messages("Engineer, Texas", qa, final_round=False)
    final = build_messages("Engineer, Texas", qa, final_round=True)
    assert "Do NOT ask" not in normal[0].content and "Do NOT ask" in final[0].content
    assert "Q: Which engineer?\nA: idk" in final[1].content


# ---- route_after_intake ----


def state(clear: bool, rounds: int, role: str | None = "Data Analyst", country: str | None = "in") -> dict:
    return {"is_clear": clear, "clarify_rounds": rounds,
            "request": HiringRequest(role=role, country_code=country)}


def test_route_clear_goes_to_plan_search() -> None:
    assert route_after_intake(state(True, 0)) == "plan_search"


def test_route_unclear_with_rounds_left_asks_user() -> None:
    assert route_after_intake(state(False, 0)) == "ask_user"
    assert route_after_intake(state(False, 1)) == "ask_user"


def test_route_rounds_exhausted_never_asks() -> None:
    assert route_after_intake(state(False, 2)) == "plan_search"


def test_route_unsearchable_request_ends_cleanly() -> None:
    assert route_after_intake(state(True, 2, country="ng")) == "finalize_no_data"
    assert route_after_intake(state(True, 2, role=None)) == "finalize_no_data"
    assert route_after_intake({"is_clear": True, "clarify_rounds": 2}) == "finalize_no_data"


# ---- pair_answers ----


def test_list_answers_pair_with_questions_and_pad_missing() -> None:
    qas = pair_answers(["Which engineer?", "Which city?"], ["software "])
    assert [(q.question, q.answer) for q in qas] == [("Which engineer?", "software"), ("Which city?", "")]


def test_single_string_answer_covers_all_questions() -> None:
    qas = pair_answers(["Which engineer?", "Which city?"], "software, Austin")
    assert len(qas) == 1 and qas[0].answer == "software, Austin" and "Which city?" in qas[0].question


def test_none_answer_is_stored_as_empty() -> None:
    assert pair_answers(["Q?"], None)[0].answer == ""
