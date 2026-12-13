"""Routing functions for conditional edges (DESIGN.md 3.4).

Pure functions of the state: no LLM calls, no side effects, so every decision the graph
makes can be unit-tested and explained. The remaining routers arrive with their milestones.
"""

from typing import Literal

from talent_scout import config
from talent_scout.state import State


def route_after_intake(state: State) -> Literal["ask_user", "plan_search", "finalize_no_data"]:
    """Ask the user, search, or stop cleanly.

    - Not clear and rounds left -> ask_user (pause for answers).
    - Clear (or rounds used up) but no role or an unsupported country -> finalize_no_data:
      there is nothing we can search, so end with a clear message (edge case 6).
    - Otherwise -> plan_search.
    """
    if not state.get("is_clear") and state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "ask_user"
    request = state.get("request")
    if request is None or not request.role or request.country_code not in config.SUPPORTED_COUNTRIES:
        return "finalize_no_data"
    return "plan_search"


def route_after_agent(state: State) -> Literal["execute_tools", "dedupe"]:
    """Run the model's tool calls, or leave the fetch loop.

    Leave when the model made no tool call (it decided it has enough) or when this round's
    tool-call budget is used up, so a model that never stops cannot loop forever (D5).
    """
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    has_calls = bool(getattr(last, "tool_calls", None))
    if has_calls and state.get("tool_call_count", 0) < config.MAX_TOOL_CALLS_PER_ROUND:
        return "execute_tools"
    return "dedupe"
