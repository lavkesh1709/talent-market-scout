"""build_graph(): wires nodes and conditional edges (DESIGN.md 3.2).

M3 builds the clarification part for real. `plan_search` and `finalize_no_data` are
placeholders that end the run; M4 and M5 replace them with the real nodes.
"""

import inspect

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from talent_scout import models
from talent_scout.nodes.clarify import ask_user
from talent_scout.nodes.intake import intake
from talent_scout.routing import route_after_intake
from talent_scout.state import State


def plan_search_placeholder(state: State) -> dict:
    """Replaced in M4 by plan_search -> agent_fetch -> ... -> finalize."""
    print("-> plan_search: not built yet (M4); stopping after intake")
    return {}


def finalize_no_data_placeholder(state: State) -> dict:
    """Replaced in M5 by the real finalize_no_data (insufficient_data brief)."""
    reason = "; ".join(state.get("errors", [])) or "Nothing to search."
    print(f"-> finalize_no_data: {reason}")
    return {"markdown": f"# No brief\n\n{reason}\n"}


def make_checkpointer() -> MemorySaver:
    """In-memory checkpointer that may load our own Pydantic models back from a checkpoint.

    LangGraph only restores types it is told are safe (newer versions block the rest),
    so we list every model class from models.py explicitly.
    """
    our_models = [
        (cls.__module__, cls.__name__)
        for _, cls in inspect.getmembers(models, inspect.isclass)
        if cls.__module__ == models.__name__
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=our_models))


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    builder = StateGraph(State)
    builder.add_node("intake", intake)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search_placeholder)
    builder.add_node("finalize_no_data", finalize_no_data_placeholder)

    builder.add_edge(START, "intake")
    # Decision 1: clarify, search, or stop (see routing.route_after_intake).
    builder.add_conditional_edges("intake", route_after_intake, ["ask_user", "plan_search", "finalize_no_data"])
    # The clarification loop is this edge, not a loop inside a node.
    builder.add_edge("ask_user", "intake")
    builder.add_edge("plan_search", END)
    builder.add_edge("finalize_no_data", END)

    # A checkpointer is required for interrupt(): it saves the state at the pause so
    # Command(resume=...) on the same thread_id continues from there.
    return builder.compile(checkpointer=checkpointer or make_checkpointer())
