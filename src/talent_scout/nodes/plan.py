"""`plan_search` node: the LLM proposes title variants and where to search; code fixes the rest.

Code owns the country (already validated by intake), the date window default and the target,
so the plan the fetch agent sees is always searchable.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout import config
from talent_scout.llm import get_gateway
from talent_scout.models import HiringRequest, SearchPlan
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
