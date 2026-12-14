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


def route_after_fetch(state: ScoutState) -> str:
    """Conditional edge #2: enough postings, or broaden and refetch.

    Fewer than 10 relevant postings and under 2 broaden retries -> broaden_query
    -> fetch_postings. Once retry_count reaches 2, continue to analyze_postings
    and say so in the brief's coverage note.
    """
    relevant = state.get("relevant_postings") or []
    rc = int(state.get("retry_count", 0))
    if len(relevant) >= 10 or (state.get("search_plan") or {}).get("unsupported"):
        return "analyze_postings"
    if rc < 2:
        return "broaden_query"
    return "analyze_postings"


def route_after_broaden(state: ScoutState) -> str:
    """After broaden_query: either fetch the new (broadened) search, or stop.

    If broaden_query found no new title + location combo (``search_plan
    broaden_exhausted``), do not call Adzuna again — end the retries and go
    straight to analysis, so ``retry_count`` reflects the real number of
    broadened searches performed.
    """
    if state.get("search_plan", {}).get("broaden_exhausted"):
        return "analyze_postings"
    return "fetch_postings"


def build_graph():
    """Build and compile the scout graph with MemorySaver."""
    builder = StateGraph(ScoutState)
    builder.add_node("parse_request", nodes.parse_request)
    builder.add_node("ask_user", nodes.ask_user)
    builder.add_node("apply_answers", nodes.apply_answers)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("fetch_postings", nodes.fetch_postings)
    builder.add_node("filter_relevant", nodes.filter_relevant)
    builder.add_node("broaden_query", nodes.broaden_query)
    builder.add_node("analyze_postings", nodes.analyze_postings)
    builder.add_node("write_brief", nodes.write_brief)

    builder.set_entry_point("parse_request")
    builder.add_conditional_edges(
        "parse_request",
        route_after_parse,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "apply_answers")
    builder.add_edge("apply_answers", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_edge("fetch_postings", "filter_relevant")
    builder.add_conditional_edges(
        "filter_relevant",
        route_after_fetch,
        {"broaden_query": "broaden_query", "analyze_postings": "analyze_postings"},
    )
    builder.add_conditional_edges(
        "broaden_query",
        route_after_broaden,
        {"fetch_postings": "fetch_postings", "analyze_postings": "analyze_postings"},
    )
    builder.add_edge("analyze_postings", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=MemorySaver())
