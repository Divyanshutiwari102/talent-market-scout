"""Graph nodes: parse_request, ask_user, apply_answers, plan_search, fetch_postings,
filter_relevant, broaden_query, analyze_postings."""

from __future__ import annotations

import math
import os
from statistics import median
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from . import model, tools
from .state import ParseRequestOut, ScoutState

_VAGUE_ANSWERS = {"any", "not sure", "unsure", "idk", "whatever", "anything", "none", "-", ""}

# Seniority tokens dropped when broadening a job title.
_SENIORITY_WORDS = {"senior", "lead", "junior", "jr", "jr.", "staff", "principal"}

# Country -> currency is an assumption (Adzuna docs don't confirm per-country
# currency); noted in run notes wherever it is used.
_COUNTRY_CURRENCY = {"us": "USD", "in": "INR", "gb": "GBP"}


def _is_vague(answer: str | None) -> bool:
    if not answer:
        return True
    return answer.strip().lower() in _VAGUE_ANSWERS


def _strips_seniority(role: str) -> str:
    """Return the role with seniority tokens removed ('Senior Data Analyst' -> 'Data Analyst')."""
    words = [w for w in role.split() if w.strip(".,").lower() not in _SENIORITY_WORDS]
    return " ".join(words).strip() or role


def _salary_midpoint(posting: dict[str, Any]) -> float | None:
    """Midpoint of salary_min/max; either bound alone is used as-is."""
    try:
        mn = float(posting.get("salary_min")) if posting.get("salary_min") is not None else None
    except (TypeError, ValueError):
        mn = None
    try:
        mx = float(posting.get("salary_max")) if posting.get("salary_max") is not None else None
    except (TypeError, ValueError):
        mx = None
    if mn is not None and mx is not None:
        return (mn + mx) / 2.0
    return mn if mn is not None else mx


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
        return {"answers": answers}  # questions cleared by apply_answers after it reads them
    return {}


def apply_answers(state: ScoutState) -> ScoutState:
    """Merge user answers into the request; vague or skipped answers become
    explicit assumptions in run notes.

    One answer maps to one field in question order; answers are never split on
    commas (main.py reads one line per question). Role and location are never
    left blank: a missing/vague answer substitutes a default and records the
    assumption so it shows up in the brief's run notes.
    """
    answers = list(state.get("answers", []))
    questions = list(state.get("questions", []))
    request = dict(state.get("request", {}))
    qa_pairs = list(state.get("qa_pairs", []))
    run_notes = list(state.get("run_notes", []))
    field_order = ["role", "location", "seniority"]

    for i, q in enumerate(questions):
        ans = answers[i] if i < len(answers) else ""
        qa_pairs.append({"question": q, "answer": ans})
        key = field_order[i] if i < len(field_order) else f"answer_{i}"
        if _is_vague(ans):
            how = "skipped (no answer)" if ans == "" else f"vague answer {ans!r}"
            run_notes.append(f"Assumption: {how} to '{q}'; field '{key}' left as-is.")
            continue
        request[key] = (ans or "").strip()

    for key in ("role", "location"):
        if not request.get(key):
            request[key] = "unspecified"
            run_notes.append(
                f"Assumption: {key} was never specified; defaulting to "
                f"'{request[key]}' so the search can still run."
            )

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

    run_notes.append(
        f"Adzuna search sent: country={country}, title={query!r}, location={location!r}"
    )
    llm = model.get_llm(tools=[tools.adzuna_search])
    pages_fetched = 0
    adzuna_count = 0
    dedupe_total = 0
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
            pages_fetched += int(tool_out.get("pages_fetched", 0) or 0)
            adzuna_count = int(tool_out.get("count", 0) or 0)
            dedupe_total += int(tool_out.get("after_dedupe", 0) or 0)
    except Exception as exc:  # Adzuna/Gemini error — record, never crash
        fetch_error = str(exc)
        run_notes.append(f"fetch_postings error: {fetch_error}")

    deduped = tools._dedupe(postings)
    updated_plan = {**plan, "adzuna_total_count": adzuna_count}
    return {
        "postings": deduped,
        "search_plan": updated_plan,
        "fetch_error": fetch_error,
        "run_notes": run_notes + (
            [f"Adzuna returned {dedupe_total} deduped posting(s) across "
             f"{pages_fetched} page(s) (Adzuna total count {adzuna_count})."]
            if pages_fetched else []
        ),
    }


def filter_relevant(state: ScoutState) -> ScoutState:
    """Keep postings whose title matches one of the search-plan title variants.

    Matching is case-insensitive substring in either direction, so close titles
    are kept rather than wrongly dropped:

      - variant "data analyst" keeps posting "Senior Data Analyst"
      - variant "data analyst" keeps posting "Analyst"
      - exact match keeps "Data Analyst"
    """
    plan = state.get("search_plan") or {}
    variants = [str(v).strip().lower() for v in (plan.get("title_variants") or []) if str(v).strip()]
    postings = state.get("postings") or []
    if not variants:
        return {"relevant_postings": list(postings)}

    relevant: list[dict[str, Any]] = []
    for p in postings:
        title = (p.get("title") or "").strip()
        title_l = title.lower()
        if any(v and (v in title_l or title_l in v) for v in variants):
            relevant.append(p)
    return {"relevant_postings": relevant}


def broaden_query(state: ScoutState) -> ScoutState:
    """Broaden the search plan, not the original request.

    Drops seniority from the title, widens the location (takes the part before
    the first comma), and relaxes the page cap. Increments retry_count — this
    is the only node that does so. The original `request` is left untouched so
    the brief can always report what was originally asked for.
    """
    plan = dict(state.get("search_plan") or {})
    request = state.get("request") or {}
    role = (request.get("role") or plan.get("query") or "").strip()
    location = (request.get("location") or plan.get("location") or "").strip()

    base = _strips_seniority(role)
    variants = [base] if base else ([role] if role else [])
    wide_location = location.split(",", 1)[0].strip() if location else location

    plan["query"] = base or role
    plan["location"] = wide_location or location
    plan["title_variants"] = variants
    plan["max_pages"] = int(plan.get("max_pages") or 1) + 1

    return {
        "search_plan": plan,
        "search_broadened": True,
        "retry_count": int(state.get("retry_count", 0)) + 1,
    }


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; values must be non-empty."""
    ordered = sorted(values)
    rank = int(math.ceil(q / 100.0 * len(ordered))) - 1
    rank = max(0, min(rank, len(ordered) - 1))
    return ordered[rank]


def analyze_postings(state: ScoutState) -> ScoutState:
    """Compute the brief from the relevant postings — all numbers in Python.

    Sets `coverage_note` when we are continuing with fewer than 10 relevant
    postings after the max two broaden retries. Narrative LLM writing and
    JSON/Markdown serialization are deferred to write_brief (next step).
    """
    relevant = state.get("relevant_postings") or []
    postings = state.get("postings") or []
    run_notes = list(state.get("run_notes", []))
    plan = state.get("search_plan") or {}
    request = state.get("request") or {}
    country = str(plan.get("country") or os.getenv("ADZUNA_COUNTRY", "us")).lower()
    currency = _COUNTRY_CURRENCY.get(country, f"{country.upper()} (assumption)")
    retry_count = int(state.get("retry_count", 0))

    n_relevant = len(relevant)
    if n_relevant < 10:
        coverage_note = (
            f"Only {n_relevant} relevant posting(s) found after {retry_count} "
            f"broadened search(es) (max 2 retries); continuing with a thin "
            f"market read — treat all figures as indicative."
        )
        run_notes.append("Coverage note: " + coverage_note)
    else:
        coverage_note = ""

    # Pay statistics — actual (non-predicted) salaries only, computed in Python.
    actual_salaries = []
    for p in relevant:
        if not tools._has_actual_salary(p):
            continue
        mid = _salary_midpoint(p)
        if mid is not None:
            actual_salaries.append(mid)

    if actual_salaries:
        med = median(actual_salaries)
        q1 = _percentile(actual_salaries, 25)
        q3 = _percentile(actual_salaries, 75)
        disclosing_pct = len(actual_salaries) / n_relevant * 100 if n_relevant else 0.0
    else:
        med = q1 = q3 = None
        disclosing_pct = 0.0

    # Top employers from company.display_name.
    employer_counts: dict[str, int] = {}
    for p in relevant:
        name = (p.get("company", {}).get("display_name") or "unknown").strip()
        employer_counts[name] = employer_counts.get(name, 0) + 1
    top_employers = sorted(employer_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]

    # Hiring outlook — hard-coded in Python; two signals only.
    adzuna_total = int(plan.get("adzuna_total_count") or 0)
    high_demand = adzuna_total >= 200
    variants_text = " ".join(plan.get("title_variants") or [])
    role_text = f"{(request.get('role') or '')} {(plan.get('query') or '')} {variants_text}".lower()
    specialised = any(tok in role_text for tok in ("senior", "lead", "staff", "principal"))
    if high_demand and specialised:
        outlook = "Hard to fill"
    elif high_demand:
        outlook = "Competitive"
    elif specialised:
        outlook = "Competitive"
    else:
        outlook = "Favourable"
    outlook_reason = (
        f"Adzuna total count {adzuna_total} ({'high' if high_demand else 'not high'} demand) "
        f"and role {'is' if specialised else 'is not'} specialised "
        f"(senior/lead tokens)."
    )

    brief = {
        "demand": {
            "relevant_postings": n_relevant,
            "fetched_total": len(postings),
            "top_employers": [{"employer": k, "count": v} for k, v in top_employers],
        },
        "pay": {
            "median": med,
            "middle_50": [q1, q3],
            "disclosing_pct": round(disclosing_pct, 1),
            "currency": currency,
            "period": "annual",
        },
        "hiring_outlook": {"label": outlook, "reason": outlook_reason},
        "coverage_note": coverage_note,
        "currency_assumption": f"One country = one currency ({country} -> {currency}); not verified against Adzuna docs.",
    }
    run_notes.append(
        f"Analysed {n_relevant} relevant posting(s) of {len(postings)} fetched; "
        f"outlook={outlook}."
    )

    return {
        "brief": brief,
        "run_notes": run_notes,
        "coverage_note": coverage_note,
    }
