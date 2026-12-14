"""`agent_fetch` and `execute_tools`: the model decides the searches, code runs them.

Why a custom execute_tools instead of LangGraph's prebuilt ToolNode: ToolNode would put the
tool's return value into the message history. We want the opposite: the full postings go
into state (`jobs_raw`), and the model only sees a one-line summary per call, which keeps
the context small and the raw posting text out of the conversation (DESIGN.md 5.4).
"""

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from talent_scout import config
from talent_scout.llm import get_gateway
from talent_scout.prompts import FETCH_SYSTEM
from talent_scout.state import State
from talent_scout.tools.adzuna_tool import get_client, search_jobs, summarize


def agent_fetch(state: State) -> dict:
    """One LLM call with the search tool bound. The model chooses the next call(s), or stops."""
    system = SystemMessage(FETCH_SYSTEM.format(max_calls=config.MAX_TOOL_CALLS_PER_ROUND))
    reply = get_gateway().call_with_tools([search_jobs], [system, *state.get("messages", [])])
    calls = len(getattr(reply, "tool_calls", []) or [])
    print(f"-> agent_fetch: {calls} tool call(s)" if calls else "-> agent_fetch: done searching")
    return {"messages": [reply]}


def execute_tools(state: State) -> dict:
    """Run every tool call in the last AI message; postings to state, summaries to messages."""
    last = state["messages"][-1]
    tool_calls = last.tool_calls if isinstance(last, AIMessage) else []
    count = state.get("tool_call_count", 0)
    seen_ids = {job.id for job in state.get("jobs_raw", [])}

    new_jobs, replies, errors, totals = [], [], [], []
    for call in tool_calls:
        if count >= config.MAX_TOOL_CALLS_PER_ROUND:
            # Every tool call must get an answer, or the provider rejects the next request.
            replies.append(ToolMessage("ERROR: tool call limit for this round reached; stop searching.", tool_call_id=call["id"]))
            continue
        count += 1
        text, jobs, error, total = run_search(call["name"], call.get("args", {}), seen_ids)
        if total is not None:
            totals.append(total)
        for job in jobs:
            seen_ids.add(job.id)
        new_jobs.extend(jobs)
        if error:
            errors.append(error)
        replies.append(ToolMessage(f"{text}; {len(seen_ids)} unique postings collected so far", tool_call_id=call["id"]))
        print(f"   {text}")

    update: dict = {"messages": replies, "jobs_raw": new_jobs, "tool_call_count": count}
    # Market size for the outlook: only before broadening, because a widened search counts another market.
    if totals and not state.get("broaden_count"):
        update["market_total"] = max([*totals, state.get("market_total", 0)])
    if errors:
        update["errors"] = errors
    return update


def run_search(name: str, args: dict[str, Any], seen_ids: set[str]) -> tuple[str, list, str | None, int | None]:
    """Execute one tool call with the client. Never raises.
    Returns (summary, new postings, error or None, Adzuna's total matching ads or None)."""
    if name != search_jobs.name:
        return f"ERROR: unknown tool '{name}'", [], None, None
    try:
        what = str(args["what"]).strip()
        where = str(args.get("where") or "").strip()
        country = str(args["country"]).strip()
        page = int(args.get("page") or 1)
        max_days_old = int(args["max_days_old"]) if args.get("max_days_old") else None
    except (KeyError, TypeError, ValueError):
        return f"ERROR: invalid arguments {args}; required: what, where, country", [], None, None

    result = get_client().fetch(what, where, country, page, max_days_old)
    summary = summarize(what, where, page, result)
    if result.error:
        return summary, [], result.error, None
    fresh = [job for job in result.jobs if job.id not in seen_ids]
    cached = " (cached)" if result.from_cache else ""
    return f"{summary}{cached}, {len(fresh)} new", fresh, None, result.total_count
