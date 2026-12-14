"""Typed state and Pydantic models for the Talent Market Scout Agent.

All state lives in :data:`ScoutState` (a TypedDict). Pydantic models are used
only for LLM structured output and the final brief; every number/statistic is
computed in Python, never by the LLM (per CLAUDE.md / PLAN.md).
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


class ClarifyingQuestion(BaseModel):
    """One clarifying question, tagged with the request field it fills."""
    field: str = Field(
        description="Request field this question fills: role, location, or seniority"
    )
    question: str = Field(description="The clarifying question text")


class ExtractedRequest(BaseModel):
    """Fields read from the request text."""
    role: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    remote_on_site: Optional[str] = None
    currency: Optional[str] = None
    country: Optional[str] = Field(default=None, description="two-letter code")


class ParseRequestOut(BaseModel):
    """LLM structured output for parse_request."""
    ambiguous: bool = Field(description="True if the request needs clarifying questions")
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="1-3 clarifying questions, each tagged with its field (only when ambiguous)",
    )
    normalized: ExtractedRequest = Field(
        default_factory=ExtractedRequest, description="Request fields the LLM could already extract"
    )


class ScoutState(TypedDict, total=False):
    """Graph state. Fields are optional (total=False) so partial updates work."""
    request: dict                # normalized hiring request
    clarification_needed: bool   # conditional edge #1: clarify or skip
    questions: list[dict]        # 1-3 clarifying questions tagged with field
    answers: list[str]           # user answers via Command(resume=...)
    qa_pairs: list[dict]         # question + answer pairs (for run notes)
    search_plan: dict            # country, title variants, location, pages, broaden_stage
    postings: list[dict]         # fetched + deduplicated postings
    relevant_postings: list[dict]# postings passing relevance filter
    retry_count: int             # incremented ONLY in broaden_query (< 2)
    search_broadened: bool       # True once we broadened
    coverage_note: str           # why we continued with few postings
    fetch_error: str | None      # last Adzuna error; never crashes
    brief: dict | None           # final Pydantic-structured brief (serialized)
    run_notes: list[str]         # Q&A, postings analysed, assumptions
    output_paths: dict | None    # paths written by write_brief
    run_id: str                  # id used to name output files
    from_original_title: int     # deduped postings from the original title search
    from_broadened: int          # deduped postings added by broadened retries


class BatchSkills(BaseModel):
    """LLM structured output for skills extraction: one skill list per posting,
    in the same order as the input batch."""
    postings: list[list[str]] = Field(
        default_factory=list,
        description="skills extracted for each posting, batch order preserved",
    )


# ---------------------------------------------------------------------------
# Pydantic brief models (every section required by CLAUDE.md)
# ---------------------------------------------------------------------------

class Insight(BaseModel):
    title: str = Field(description="Insight title")
    text: str = Field(description="Insight narrative (2-3 sentences)")
    confidence: str = Field(description="High / Medium / Low")
    posting_count: int = Field(description="Number of postings the insight is based on")


class Demand(BaseModel):
    relevant_postings: int
    fetched_total: int
    from_original_title: int = Field(
        default=0, description="deduped postings from the original title search"
    )
    from_broadened: int = Field(
        default=0, description="deduped postings added by broadened retries"
    )
    recency_pct: float = Field(description="% of relevant postings posted within 14 days")
    top_employers: list[dict] = Field(description="[{employer, count}, ...] top 5")


class Pay(BaseModel):
    median: Optional[float]
    middle_50: list[Optional[float]] = Field(description="[q1, q3]")
    disclosing_pct: float = Field(description="% of relevant postings disclosing actual pay")
    currency: str
    period: str = Field(description="annual")


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    label: str = Field(description="Favourable / Competitive / Hard to fill")
    reason: str = Field(description="one-line reason")


class Brief(BaseModel):
    """Final market brief — one model, every section required by CLAUDE.md."""
    summary: str = Field(description="2-3 sentence summary")
    insights: list[Insight]
    demand: Demand
    pay: Pay
    skills: dict[str, int] = Field(description="skill -> posting count, variants merged, once per posting")
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: list[str]


# ---------------------------------------------------------------------------
# Gemini narrative: ONE call writes the summary + 3-4 insights.
# Python passes all numbers as facts; the model must not invent any.
# Python sets confidence and posting_count on every insight.
# ---------------------------------------------------------------------------

class NarrativeInsight(BaseModel):
    title: str = Field(description="Short insight title, e.g. 'Demand — act fast'")
    text: str = Field(description="One actionable sentence telling the recruiter what to do")


class NarrativeOut(BaseModel):
    """Single Gemini call output: summary + 3-4 actionable insights."""
    summary: str = Field(description="2-3 sentence market summary")
    insights: list[NarrativeInsight] = Field(
        description="3-4 insights, each telling the recruiter what to DO",
        min_length=3,
        max_length=4,
    )
