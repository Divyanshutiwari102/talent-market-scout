"""LangGraph StateGraph build with conditional routing and MemorySaver."""

from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import ScoutState
from . import nodes


def route_after_parse(state: ScoutState) -> str:
    """Conditional edge #1: clarify or skip."""
    if state.get("clarification_needed"):
        return "ask_user"
    return "plan_search"


def build_graph():
    """Build and compile the scout graph with MemorySaver."""
    builder = StateGraph(ScoutState)
    builder.add_node("parse_request", nodes.parse_request)
    builder.add_node("ask_user", nodes.ask_user)
    builder.add_node("apply_answers", nodes.apply_answers)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("fetch_postings", nodes.fetch_postings)

    builder.set_entry_point("parse_request")
    builder.add_conditional_edges(
        "parse_request",
        route_after_parse,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "apply_answers")
    builder.add_edge("apply_answers", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_edge("fetch_postings", END)

    return builder.compile(checkpointer=MemorySaver())
