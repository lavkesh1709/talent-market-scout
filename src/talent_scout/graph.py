"""build_graph(): wires nodes and conditional edges (DESIGN.md 3.2).

The full pipeline: clarification, search with a model-driven fetch loop, dedupe and relevance,
broadening, statistics, skill analysis, and a brief that is validated and retried.
"""

import inspect

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from talent_scout import models
from talent_scout.nodes.analyze import analyze_batch, fan_out_batches, merge_skills
from talent_scout.nodes.approve import approve_plan
from talent_scout.nodes.brief import synthesize_brief
from talent_scout.nodes.clarify import ask_user
from talent_scout.nodes.fetch import agent_fetch, execute_tools
from talent_scout.nodes.filtering import dedupe_node, filter_relevance
from talent_scout.nodes.finalize import finalize, finalize_no_data
from talent_scout.nodes.intake import intake
from talent_scout.nodes.plan import broaden_search, plan_search
from talent_scout.nodes.stats_node import compute_stats
from talent_scout.nodes.validate import validate_brief
from talent_scout.routing import route_after_agent, route_after_intake, route_after_validate, route_enough
from talent_scout.state import State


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


def build_graph(checkpointer: BaseCheckpointSaver | None = None, review_plan: bool = False) -> CompiledStateGraph:
    """`review_plan` turns on Extra A (the plan-approval pause). The CLI turns it on; tests of
    other parts leave it off so they do not have to answer a second pause."""
    builder = StateGraph(State)
    builder.add_node("intake", intake)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("agent_fetch", agent_fetch)
    builder.add_node("execute_tools", execute_tools)
    builder.add_node("dedupe", dedupe_node)
    builder.add_node("filter_relevance", filter_relevance)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("compute_stats", compute_stats)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("merge_skills", merge_skills)
    builder.add_node("synthesize_brief", synthesize_brief)
    builder.add_node("validate_brief", validate_brief)
    builder.add_node("finalize", finalize)
    builder.add_node("finalize_no_data", finalize_no_data)

    builder.add_edge(START, "intake")
    # Decision 1: clarify, search, or stop (see routing.route_after_intake).
    builder.add_conditional_edges("intake", route_after_intake, ["ask_user", "plan_search", "finalize_no_data"])
    # The clarification loop is this edge, not a loop inside a node.
    builder.add_edge("ask_user", "intake")

    if review_plan:
        # Extra A: pause for the user to approve or edit the plan before any Adzuna call.
        builder.add_node("approve_plan", approve_plan)
        builder.add_edge("plan_search", "approve_plan")
        builder.add_edge("approve_plan", "agent_fetch")
    else:
        builder.add_edge("plan_search", "agent_fetch")
    # Tool loop: the model asks for searches, execute_tools runs them, the model sees the
    # summaries and decides again; route_after_agent ends the loop (see routing).
    builder.add_conditional_edges("agent_fetch", route_after_agent, ["execute_tools", "dedupe"])
    builder.add_edge("execute_tools", "agent_fetch")

    builder.add_edge("dedupe", "filter_relevance")
    # Decision 2: enough relevant postings? Broaden and fetch again, give up, or analyse.
    builder.add_conditional_edges("filter_relevance", route_enough, ["broaden_search", "finalize_no_data", "compute_stats"])
    # The broaden loop is this edge back into the fetch loop (at most MAX_BROADEN_RETRIES times).
    builder.add_edge("broaden_search", "agent_fetch")

    # Fan-out: one parallel analyze_batch branch per batch of 25 postings (Send API);
    # fan-in: merge_skills runs once, after all branches, with their results merged by reducers.
    builder.add_conditional_edges("compute_stats", fan_out_batches, ["analyze_batch", "merge_skills"])
    builder.add_edge("analyze_batch", "merge_skills")
    builder.add_edge("merge_skills", "synthesize_brief")
    builder.add_edge("synthesize_brief", "validate_brief")
    # Decision 3: brief passes the checks, or retry with the errors (at most MAX_BRIEF_ATTEMPTS).
    builder.add_conditional_edges("validate_brief", route_after_validate, ["synthesize_brief", "finalize"])
    builder.add_edge("finalize", END)
    builder.add_edge("finalize_no_data", END)

    # A checkpointer is required for interrupt(): it saves the state at the pause so
    # Command(resume=...) on the same thread_id continues from there.
    return builder.compile(checkpointer=checkpointer or make_checkpointer())
