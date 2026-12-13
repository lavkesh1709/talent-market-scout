"""`plan_search` node: the LLM proposes title variants and where to search; code fixes the rest.

Code owns the country (already validated by intake), the date window default and the target,
so the plan the fetch agent sees is always searchable.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout import config
from talent_scout.llm import get_gateway
from talent_scout.models import HiringRequest, SearchPlan
from talent_scout.stats import SENIORITY_WORDS, normalise, strip_seniority
from talent_scout.prompts import FETCH_START, PLAN_SYSTEM, PLAN_USER
from talent_scout.state import State

MAX_TITLES = 5


def plan_search(state: State) -> dict:
    request = state["request"]
    messages = [
        SystemMessage(PLAN_SYSTEM),
        HumanMessage(PLAN_USER.format(
            request=request.model_dump_json(exclude_none=True),
            assumptions="; ".join(state.get("assumptions", [])) or "none",
        )),
    ]
    plan = apply_plan_rules(get_gateway().call_structured(SearchPlan, messages), request)
    print(f"-> plan_search: {plan.title_variants} in '{plan.where or 'whole country'}' ({plan.country_code})")
    # The plan becomes the first message of the fetch conversation (see agent_fetch).
    return {"search_plan": plan, "messages": [HumanMessage(fetch_start_message(plan))], "tool_call_count": 0}


def apply_plan_rules(plan: SearchPlan, request: HiringRequest) -> SearchPlan:
    """Pure function: make the LLM's plan safe to execute."""
    titles: list[str] = []
    for title in plan.title_variants:
        clean = " ".join(title.split()).lower()
        if clean and clean not in titles:
            titles.append(clean)
    main = (request.role or "").strip().lower()
    if main and main not in titles:
        titles.insert(0, main)  # the user's own role is always searched
    where = plan.where.strip()
    if request.location_scope == "country":
        where = ""  # whole-country search: Adzuna's 'where' must be empty
    return SearchPlan(
        title_variants=titles[:MAX_TITLES],
        where=where,
        country_code=request.country_code or plan.country_code.strip().lower(),
        max_days_old=plan.max_days_old if plan.max_days_old and plan.max_days_old > 0 else config.DEFAULT_MAX_DAYS_OLD,
        target_postings=config.TARGET_POSTINGS,
    )


def fetch_start_message(plan: SearchPlan) -> str:
    return FETCH_START.format(
        titles=", ".join(f'"{t}"' for t in plan.title_variants),
        where=plan.where,
        country=plan.country_code,
        max_days_old=plan.max_days_old if plan.max_days_old else "no limit",
        target=plan.target_postings,
    )


# ---------- broaden_search (code only, DESIGN.md 5.9) ----------

def broaden_search(state: State) -> dict:
    """Deterministic ladder, so behaviour is predictable and explainable:
    level 1: looser titles and a doubled date window; level 2: wider geography
    (or, if the search is already country-wide, no date limit)."""
    level = state.get("broaden_level", 0) + 1
    relevant = len(state.get("jobs_relevant", []))
    plan, step = broaden_plan(state["search_plan"], state["request"], level)
    log_line = f"Level {level} (only {relevant} relevant postings, need {config.MIN_RELEVANT_POSTINGS}): {step}"
    print(f"-> broaden_search: {log_line}")

    messages = close_open_tool_calls(state.get("messages", []))
    messages.append(HumanMessage(
        f"Only {relevant} relevant postings so far. The plan was broadened: {step}.\n"
        "In this round, search page 1 of EVERY title below before stopping: the running total also counts "
        "earlier postings that did not match the role.\n\n" + fetch_start_message(plan)
    ))
    return {
        "search_plan": plan,
        "broaden_count": state.get("broaden_count", 0) + 1,
        "broaden_level": level,
        "broaden_log": [log_line],
        "tool_call_count": 0,  # each fetch round gets its own budget
        "messages": messages,
    }


def broaden_plan(plan: SearchPlan, request: HiringRequest, level: int) -> tuple[SearchPlan, str]:
    """Pure function: the next plan on the ladder and a human-readable description of the change."""
    if level == 1:
        titles = loosen_titles(plan.title_variants)
        added = [t for t in titles if t not in plan.title_variants]
        days = plan.max_days_old * 2 if plan.max_days_old else None
        new = plan.model_copy(update={"title_variants": titles, "max_days_old": days})
        title_part = f"added titles {', '.join(added)}" if added else "no looser titles available"
        return new, f"{title_part}; date window {plan.max_days_old} to {days or 'unlimited'} days"

    if plan.where and request.location_scope in ("city", "region"):
        country = config.COUNTRY_NAMES.get(plan.country_code, plan.country_code)
        new = plan.model_copy(update={"where": ""})
        return new, f"widened location from {plan.where} to all of {country}"
    new = plan.model_copy(update={"max_days_old": None})
    return new, "removed the date limit (location already as wide as the request allows)"


def loosen_titles(titles: list[str]) -> list[str]:
    """Level-1 titles: precise titles stay first, looser forms of the MAIN title are added after it,
    and seniority words are dropped from the rest; at most MAX_TITLES.

    Only the main title gets the "last two words" core ("clinical data analyst" -> "data analyst"):
    doing it to every variant produced different jobs ("data coordinator").
    """
    main, others = titles[0], titles[1:]
    main_words = [w for w in normalise(main).split() if w not in SENIORITY_WORDS]
    looser_main = [" ".join(main_words)]
    if len(main_words) > 2:
        looser_main.append(" ".join(main_words[-2:]))
    others_loose = [strip_seniority(t) for t in others]

    result: list[str] = []
    for title in [main, *looser_main, *others_loose]:
        if title and title not in result:
            result.append(title)
    return result[:MAX_TITLES]


def close_open_tool_calls(messages: list) -> list:
    """If the fetch loop stopped at its call limit, the model's last tool calls were never run.
    Providers reject a conversation with unanswered tool calls, so answer them before adding
    the new instruction."""
    if not messages or not isinstance(messages[-1], AIMessage) or not messages[-1].tool_calls:
        return []
    return [ToolMessage("Not run: the search round ended.", tool_call_id=call["id"]) for call in messages[-1].tool_calls]
