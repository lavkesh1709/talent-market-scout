"""`intake` node: parse the request (plus any answers) into a HiringRequest and judge clarity.

The LLM understands the text; code then enforces the hard rules (`apply_intake_rules`),
so the routing decision never depends on the model following every instruction.
"""

import re

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config
from talent_scout.llm import get_gateway
from talent_scout.models import QA, HiringRequest, IntakeResult
from talent_scout.prompts import INTAKE_FINAL_ROUND, INTAKE_SYSTEM, INTAKE_USER
from talent_scout.state import State

MAX_QUESTIONS = 3
# Common slips the model makes for country codes.
_COUNTRY_ALIASES = {"uk": "gb", "usa": "us", "ind": "in"}


def intake(state: State) -> dict:
    rounds = state.get("clarify_rounds", 0)
    final_round = rounds >= config.MAX_CLARIFY_ROUNDS
    messages = build_messages(state.get("raw_request", ""), state.get("clarifications", []), final_round)

    raw = get_gateway().call_structured(IntakeResult, messages)
    raw.request = keep_unsupported_country(raw.request, state.get("request"), state.get("clarifications", []))
    result = apply_intake_rules(raw, final_round)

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


def keep_unsupported_country(new: HiringRequest, previous: HiringRequest | None, clarifications: list[QA]) -> HiringRequest:
    """Edge case 6: only the user may swap an unsupported country for a supported one.

    In testing, the model answered "idk" with London for "Data Analyst, Lagos". A switch is kept
    only if an answer names the new place (its city, country name or code); otherwise the old
    country stays, and route_after_intake ends the run cleanly instead of searching somewhere unasked.
    """
    old = (previous.country_code or "").lower() if previous else ""
    if not old or old in config.SUPPORTED_COUNTRIES or new.country_code == old:
        return new
    answers = " ".join(qa.answer for qa in clarifications).lower()
    names = [new.location_text, config.COUNTRY_NAMES.get(new.country_code or "", ""), new.country_code]
    if any(name and _mentions(answers, name) for name in names):
        return new
    return new.model_copy(update={"country_code": old, "location_text": previous.location_text,
                                  "location_scope": previous.location_scope})


def _mentions(text: str, name: str) -> bool:
    """Whole-word match, so 'us' is not found inside 'focus'."""
    return re.search(rf"\b{re.escape(name.lower())}\b", text) is not None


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
            # Code asks this one itself, so the model's own version of it is dropped (live run: Lagos got
            # "Job data for Lagos is not available..." and "Adzuna does not support Nigeria..." together).
            questions = [q for q in questions if not asks_about_country(q)]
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


def asks_about_country(question: str) -> bool:
    """True for a question about which (supported) country to search."""
    text = question.lower()
    return "countr" in text or "support" in text or "not available" in text


# Words that carry no topic, left out when comparing questions.
_FILLER = {"a", "an", "the", "do", "does", "you", "your", "i", "should", "would", "could", "like", "to", "for",
           "in", "of", "or", "and", "is", "are", "me", "mean", "please", "e", "g", "eg", "which", "what", "want"}


def topic_words(question: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _FILLER}


def near_duplicates(a: str, b: str) -> bool:
    """Two questions about the same thing: at least 80% of the shorter one's topic words are in the other
    ("Which city?" and "Which city do you mean, e.g. Austin or Dallas?")."""
    wa, wb = topic_words(a), topic_words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    return len(wa & wb) / min(len(wa), len(wb)) >= 0.8


def _dedupe(items: list[str]) -> list[str]:
    """Drop repeated and near-duplicate questions; of two near-duplicates, keep the more detailed one
    in the place of the first."""
    unique: list[str] = []
    for item in items:
        match = next((i for i, kept in enumerate(unique) if near_duplicates(kept, item)), None)
        if match is None:
            unique.append(item)
        elif len(topic_words(item)) > len(topic_words(unique[match])):
            unique[match] = item
    return unique
