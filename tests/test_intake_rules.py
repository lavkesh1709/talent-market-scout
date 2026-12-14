"""Code-enforced intake rules, routing after intake, and answer pairing. No LLM."""

from fakes import intake_result
from talent_scout.models import QA, HiringRequest
from talent_scout.nodes.clarify import pair_answers
from talent_scout.nodes.intake import apply_intake_rules, build_messages, keep_unsupported_country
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


# ---------- edge case 6: the model may not pick a country for the user ----------


def test_an_unasked_country_swap_is_reverted() -> None:
    lagos = HiringRequest(role="Data Analyst", location_text="Lagos", country_code="ng")
    london = HiringRequest(role="Data Analyst", location_text="London", country_code="gb")
    idk = [QA(question="Which supported country?", answer="idk")]
    kept = keep_unsupported_country(london, lagos, idk)
    assert kept.country_code == "ng" and kept.location_text == "Lagos"


def test_a_swap_the_user_asked_for_is_kept() -> None:
    lagos = HiringRequest(role="Data Analyst", location_text="Lagos", country_code="ng")
    for answer, new in [("London please", HiringRequest(role="Data Analyst", location_text="London", country_code="gb")),
                        ("try the United Kingdom", HiringRequest(role="Data Analyst", location_text=None, country_code="gb")),
                        ("ZA", HiringRequest(role="Data Analyst", location_text=None, country_code="za"))]:
        assert keep_unsupported_country(new, lagos, [QA(question="Which?", answer=answer)]) is new
    # nothing to guard on the first pass, or when the old country was supported
    assert keep_unsupported_country(lagos, None, []) is lagos
    pune = HiringRequest(role="Data Analyst", location_text="Pune", country_code="in")
    assert keep_unsupported_country(pune, HiringRequest(role="Data Analyst", country_code="gb"), []) is pune


# ---------- near-duplicate questions (live run: Lagos asked the same thing twice) ----------


def test_the_models_own_country_question_is_dropped_when_code_asks_it() -> None:
    from talent_scout.models import HiringRequest

    lagos = intake_result(clear=False, questions=[
        "Adzuna does not support Nigeria (Lagos). Which supported country would you like to search instead, "
        "e.g. United Kingdom, United States or India?"])
    lagos.request = HiringRequest(role="Data Analyst", location_text="Lagos", country_code="ng")
    out = apply_intake_rules(lagos, final_round=False)
    assert len(out.questions) == 1 and out.questions[0].startswith("Job data for Lagos is not available.")


def test_near_duplicates_keep_the_more_detailed_question() -> None:
    qs = ["Which city?", "Which kind of engineer do you mean, e.g. software or civil?",
          "Which city do you mean, e.g. Austin, Houston or Dallas?"]
    out = apply_intake_rules(intake_result(clear=False, questions=qs), final_round=False)
    assert out.questions == ["Which city do you mean, e.g. Austin, Houston or Dallas?",
                             "Which kind of engineer do you mean, e.g. software or civil?"]


def test_different_questions_are_all_kept() -> None:
    qs = ["Which kind of engineer do you mean, e.g. software, civil, mechanical or electrical?",
          "Should I search the whole of Texas or one city, e.g. Austin, Houston or Dallas?"]
    assert apply_intake_rules(intake_result(clear=False, questions=qs), final_round=False).questions == qs
