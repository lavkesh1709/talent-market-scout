"""`approve_plan` node (Extra A): a second pause where the user approves or edits the search plan.

Same pattern as `ask_user`: `interrupt()` is the first thing the node does, so re-running the
node on resume has no side effects. The resume value is APPROVED or a non-empty dict of edits:
{"titles": [...], "where": "...", "max_days_old": int | None}. (Not None or {}: LangGraph reads
resume=None as "no answer" and an empty dict as a map of interrupt ids.) Edits are applied by code,
not by the LLM, so the user gets exactly what they typed. The country cannot be edited:
intake already checked that Adzuna covers it.
"""

from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from talent_scout.models import QA, SearchPlan
from talent_scout.nodes.plan import MAX_TITLES, fetch_start_message
from talent_scout.prompts import PLAN_EDITED
from talent_scout.state import State

PLAN_QUESTION = "Approve the search plan?"
APPROVED = "approved"


def approve_plan(state: State) -> dict:
    plan = state["search_plan"]
    reply = interrupt({"plan": plan_for_review(plan)})  # pauses here; returns APPROVED or the edits

    edited, changes = apply_plan_edits(plan, reply)
    if not changes:
        print("-> approve_plan: approved")
        return {"clarifications": [QA(question=PLAN_QUESTION, answer="approved")]}
    print(f"-> approve_plan: edited ({'; '.join(changes)})")
    return {
        "search_plan": edited,
        # The fetch agent already saw the old plan; a new message tells it which plan now applies.
        "messages": [HumanMessage(PLAN_EDITED + fetch_start_message(edited))],
        "clarifications": [QA(question=PLAN_QUESTION, answer="edited: " + "; ".join(changes))],
    }


def plan_for_review(plan: SearchPlan) -> dict[str, Any]:
    """What the user sees (and may change)."""
    return {"titles": plan.title_variants, "where": plan.where, "country": plan.country_code,
            "max_days_old": plan.max_days_old}


def apply_plan_edits(plan: SearchPlan, reply: object) -> tuple[SearchPlan, list[str]]:
    """Pure function: apply the user's edits; anything empty or invalid keeps the planned value."""
    if not isinstance(reply, dict):
        return plan, []  # APPROVED (or any other non-dict): keep the plan as is
    update: dict[str, Any] = {}
    changes: list[str] = []

    titles = clean_titles(reply.get("titles"))
    if titles and titles != plan.title_variants:
        update["title_variants"] = titles
        changes.append("titles " + ", ".join(titles))

    where = reply.get("where")
    if isinstance(where, str) and where.strip() != plan.where:
        update["where"] = where.strip()
        changes.append(f"where '{where.strip()}'" if where.strip() else "whole country")

    if "max_days_old" in reply:
        days = reply["max_days_old"]
        days = None if days in (None, 0) else days
        if (days is None or (isinstance(days, int) and days > 0)) and days != plan.max_days_old:
            update["max_days_old"] = days
            changes.append(f"last {days} days" if days else "no date limit")

    return plan.model_copy(update=update), changes


def clean_titles(raw: object) -> list[str]:
    """Accept a list or a comma-separated string; lowercase, trim, drop repeats, keep at most 5."""
    items = raw.split(",") if isinstance(raw, str) else raw if isinstance(raw, list) else []
    titles: list[str] = []
    for item in items:
        clean = " ".join(str(item).split()).lower()
        if clean and clean not in titles:
            titles.append(clean)
    return titles[:MAX_TITLES]
