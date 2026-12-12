"""Typed state and Pydantic models for the Talent Market Scout Agent.

All state lives in :data:`ScoutState` (a TypedDict). Pydantic models are used
only for LLM structured output; every number/statistic is computed in Python,
never by the LLM (per CLAUDE.md / PLAN.md).
"""

from __future__ import annotations

from typing import TypedDict, Optional

from pydantic import BaseModel, Field


class JobRequest(BaseModel):
    """Normalized hiring request — single source of truth for fetching/briefing."""
    role: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    remote_on_site: Optional[str] = None
    currency: Optional[str] = None


class ParseRequestOut(BaseModel):
    """LLM structured output for parse_request."""
    ambiguous: bool = Field(description="True if the request needs clarifying questions")
    questions: list[str] = Field(
        description="1-3 clarifying questions (only when ambiguous is True)"
    )
    normalized: dict = Field(description="Request fields the LLM could already extract")


class ScoutState(TypedDict, total=False):
    """Graph state. Fields are optional (total=False) so partial updates work."""
    request: dict                # normalized hiring request
    clarification_needed: bool   # conditional edge #1: clarify or skip
    questions: list[str]         # 1-3 LLM-generated clarifying questions
    answers: list[str]           # user answers via Command(resume=...)
    qa_pairs: list[dict]         # question + answer pairs (for run notes)
    search_plan: dict            # country, title variants, location, pages
    postings: list[dict]         # fetched + deduplicated postings
    relevant_postings: list[dict]# postings passing relevance filter
    retry_count: int             # incremented ONLY in broaden_query (< 2)
    search_broadened: bool       # True once we broadened
    coverage_note: str           # why we continued with few postings
    fetch_error: str | None      # last Adzuna error; never crashes
    brief: dict | None           # final Pydantic-structured brief
    run_notes: list[str]         # Q&A, postings analysed, assumptions
