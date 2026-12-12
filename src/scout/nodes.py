"""Graph nodes: parse_request, ask_user, apply_answers, plan_search, fetch_postings."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from . import model, tools
from .state import ParseRequestOut, ScoutState

_VAGUE_ANSWERS = {"any", "not sure", "unsure", "idk", "whatever", "anything", "none", "-", ""}


def _is_vague(answer: str | None) -> bool:
    if not answer:
        return True
    return answer.strip().lower() in _VAGUE_ANSWERS


def parse_request(state: ScoutState) -> ScoutState:
    """Normalize the hiring request; decide ambiguous vs clear.

    LLM with Pydantic structured output (json_schema). On LLM failure, a
    rule-based fallback (missing role/location → clarify) is used; never crashes.
    """
    request = dict(state.get("request", {}))
    run_notes = list(state.get("run_notes", []))
    llm = model.get_llm(structured=ParseRequestOut)
    prompt = (
        "User hiring request: "
        f"{request}\n"
        "Decide if it is ambiguous and needs clarifying questions. "
        "A request is ambiguous if the role or location is missing, or the role "
        "is too vague (e.g. just 'Engineer'). If ambiguous, draft 1-3 clarifying "
        "questions. Extract any fields you already know into `normalized`."
    )
    ambiguous = not request.get("role") or not request.get("location")
    questions: list[str] = []
    normalized: dict = {}
    try:
        out = llm.invoke(prompt)
        ambiguous = bool(getattr(out, "ambiguous", ambiguous))
        questions = list(getattr(out, "questions", []) or [])[:3]
        normalized = dict(getattr(out, "normalized", {}) or {})
    except Exception as exc:  # Gemini failure — state it clearly, never hide
        run_notes.append(f"Gemini parse_request failed: {exc}; using rule-based fallback.")
        if not request.get("role"):
            questions.append("What job role are you hiring for?")
        if not request.get("location"):
            questions.append("What location?")
    merged = {**request, **normalized}
    return {
        "request": merged,
        "clarification_needed": ambiguous and bool(questions),
        "questions": questions,
        "run_notes": run_notes,
    }


def ask_user(state: ScoutState) -> ScoutState:
    """Clarification pause via interrupt().

    First call: interrupt(questions) and the graph pauses. On
    Command(resume=...) the node restarts, interrupt() returns the resume
    value, and we save the answers (guarded so it never re-asks).
    """
    questions = list(state.get("questions", []))
    result = interrupt({"questions": questions})  # pauses first time
    if result is not None:  # resumed with user answers
        answers = result if isinstance(result, list) else [result]
        return {"answers": answers, "questions": []}
    return {}


def apply_answers(state: ScoutState) -> ScoutState:
    """Merge user answers into the request; vague answers become assumptions."""
    answers = list(state.get("answers", []))
    questions = list(state.get("questions", []))
    request = dict(state.get("request", {}))
    qa_pairs = list(state.get("qa_pairs", []))
    run_notes = list(state.get("run_notes", []))
    field_order = ["role", "location", "seniority"]
    for i, ans in enumerate(answers):
        q = questions[i] if i < len(questions) else f"Q{i + 1}"
        qa_pairs.append({"question": q, "answer": ans})
        if _is_vague(ans):
            run_notes.append(
                f"Assumption: vague answer '{ans}' to '{q}'; keeping prior value/blank."
            )
            continue
        key = field_order[i] if i < len(field_order) else f"answer_{i}"
        request[key] = (ans or "").strip()
    return {
        "request": request,
        "qa_pairs": qa_pairs,
        "run_notes": run_notes,
        "questions": [],
    }


def plan_search(state: ScoutState) -> ScoutState:
    """Choose country, title variants, location, page caps (ADZUNA_MAX_PAGES=1)."""
    request = state.get("request") or {}
    role = (request.get("role") or "").strip()
    location = (request.get("location") or "").strip()
    loc_lower = location.lower()
    country = os.getenv("ADZUNA_COUNTRY", "us")
    if any(c in loc_lower for c in ("bangalore", "india", "mumbai", "delhi")):
        country = "in"
    elif any(c in loc_lower for c in ("us", "usa", "texas", "california", "new york")):
        country = "us"
    plan = {
        "country": country,
        "query": role,
        "location": location,
        "title_variants": [role],
        "max_pages": int(os.getenv("ADZUNA_MAX_PAGES", "1")),
    }
    return {"search_plan": plan}


def fetch_postings(state: ScoutState) -> ScoutState:
    """Gemini calls the real Adzuna @tool via bind_tools; Python paginates.

    Query/location are lowercased and trimmed so the Adzuna response cache is
    reused. Never sends salary_period/include_salary_details.
    """
    plan = state.get("search_plan") or {}
    request = state.get("request") or {}
    query = (plan.get("query") or request.get("role") or "").strip().lower()
    location = (plan.get("location") or request.get("location") or "").strip().lower()
    country = plan.get("country") or os.getenv("ADZUNA_COUNTRY", "us")
    run_notes = list(state.get("run_notes", []))
    fetch_error: str | None = None
    postings: list[dict[str, Any]] = []

    if not query or not location:
        fetch_error = "Blank role or location after assumptions; skipping fetch."
        run_notes.append(fetch_error)
        return {"postings": [], "fetch_error": fetch_error, "run_notes": run_notes}

    llm = model.get_llm(tools=[tools.adzuna_search])
    try:
        result = llm.invoke([
            HumanMessage(
                content=(
                    "Use the adzuna_search tool to find "
                    f"{query} jobs in {location}, country {country}. "
                    "Pass the query and location already lowercased and trimmed."
                )
            )
        ])
        tool_calls = getattr(result, "tool_calls", None) or []
        if not tool_calls:
            run_notes.append("Gemini did not call the Adzuna tool; no postings fetched.")
        for tc in tool_calls:
            if tc.get("name") != "adzuna_search":
                continue
            model.count_adzuna_tool_call()
            args = dict(tc.get("args", {}) or {})
            args["query"] = (args.get("query") or query).strip().lower()
            args["location"] = (args.get("location") or location).strip().lower()
            args["country"] = args.get("country") or country
            tool_out = tools.adzuna_search.invoke(args)
            postings.extend(tool_out.get("results", []) or [])
    except Exception as exc:  # Adzuna/Gemini error — record, never crash
        fetch_error = str(exc)
        run_notes.append(f"fetch_postings error: {fetch_error}")

    deduped = tools._dedupe(postings)
    return {
        "postings": deduped,
        "fetch_error": fetch_error,
        "run_notes": run_notes,
    }
