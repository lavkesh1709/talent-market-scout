"""`intake` node: parse the request (plus any answers) into a HiringRequest and judge clarity.

The LLM understands the text; code then enforces the hard rules (`apply_intake_rules`),
so the routing decision never depends on the model following every instruction.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config
from talent_scout.llm import get_gateway
from talent_scout.models import QA, IntakeResult
from talent_scout.prompts import INTAKE_FINAL_ROUND, INTAKE_SYSTEM, INTAKE_USER
from talent_scout.state import State

MAX_QUESTIONS = 3
# Common slips the model makes for country codes.
_COUNTRY_ALIASES = {"uk": "gb", "usa": "us", "ind": "in"}


def intake(state: State) -> dict:
    rounds = state.get("clarify_rounds", 0)
    final_round = rounds >= config.MAX_CLARIFY_ROUNDS
    messages = build_messages(state.get("raw_request", ""), state.get("clarifications", []), final_round)

    result = apply_intake_rules(get_gateway().call_structured(IntakeResult, messages), final_round)

    update: dict = {"request": result.request, "is_clear": result.is_clear, "pending_questions": result.questions}
    if result.is_clear:
        # `assumptions` is an append-only list, and intake can run up to 3 times;
        # only the final pass reflects the request we will search, so only it records assumptions.
        update["assumptions"] = result.assumptions
        country = result.request.country_code
        if country not in config.SUPPORTED_COUNTRIES:
            update["errors"] = [unsupported_country_message(result.request.location_text, country)]
        elif not result.request.role:
            update["errors"] = ["No job role could be identified from the request and answers."]
    status = "clear" if result.is_clear else f"{len(result.questions)} question(s)"
    print(f"-> intake (round {rounds + 1}): {result.request.role} / {result.request.location_text} [{status}]")
    return update


def build_messages(raw_request: str, clarifications: list[QA], final_round: bool) -> list:
    answers = "\n".join(f"Q: {qa.question}\nA: {qa.answer or '(no answer)'}" for qa in clarifications) or "(none yet)"
    system = INTAKE_SYSTEM + (INTAKE_FINAL_ROUND if final_round else "")
    return [SystemMessage(system), HumanMessage(INTAKE_USER.format(request=raw_request, answers=answers))]


def apply_intake_rules(result: IntakeResult, final_round: bool) -> IntakeResult:
    """Hard rules applied by code after the LLM call. Pure function, unit-tested."""
    request = result.request.model_copy()
    code = (request.country_code or "").strip().lower()
    request.country_code = _COUNTRY_ALIASES.get(code, code) or None

    questions = [q.strip() for q in result.questions if q and q.strip()]
    supported = request.country_code in config.SUPPORTED_COUNTRIES
    is_clear = result.is_clear and bool(request.role) and supported

    if final_round:
        # Rounds exhausted (D1): never ask again. Missing role or an unsupported country
        # is handled by route_after_intake, which ends the run cleanly instead of searching.
        is_clear, questions = True, []
    elif is_clear:
        questions = []
    else:
        if request.country_code and not supported:
            questions.insert(0, unsupported_country_question(request.location_text))
        if not questions:
            questions = ["Which job role and which city or country should I search? E.g. 'Data Analyst in Pune, India'."]

    return IntakeResult(
        request=request,
        is_clear=is_clear,
        questions=_dedupe(questions)[:MAX_QUESTIONS],
        assumptions=[a.strip() for a in result.assumptions if a and a.strip()],
    )


def unsupported_country_question(location: str | None) -> str:
    examples = ", ".join(list(config.COUNTRY_NAMES.values())[:6])
    return (
        f"Job data for {location or 'that location'} is not available. "
        f"Which supported country should I search instead, e.g. {examples}?"
    )


def unsupported_country_message(location: str | None, country: str | None) -> str:
    where = location or country or "the requested location"
    supported = ", ".join(config.COUNTRY_NAMES.values())
    return f"Job data for {where} is not available: Adzuna covers only {supported}."


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item.lower() not in seen:
            seen.add(item.lower())
            unique.append(item)
    return unique
