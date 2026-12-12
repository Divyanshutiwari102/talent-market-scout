"""Graph nodes: parse_request, ask_user, apply_answers, plan_search, fetch_postings,
filter_relevant, broaden_query, analyze_postings, write_brief."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from . import model, tools, analysis
from .state import (
    ParseRequestOut,
    ClarifyingQuestion,
    ScoutState,
    BatchSkills,
    Brief,
    Demand,
    Pay,
    Insight,
    Recommendations,
    HiringOutlook,
)

_VAGUE_ANSWERS = {"any", "not sure", "unsure", "idk", "whatever", "anything", "none", "-", ""}

# Seniority tokens dropped when broadening a job title.
_SENIORITY_WORDS = {"senior", "lead", "junior", "jr", "jr.", "staff", "principal"}

# Country -> currency is an assumption (Adzuna docs don't confirm per-country
# currency); noted in run notes wherever it is used.
_COUNTRY_CURRENCY = {"us": "USD", "in": "INR", "gb": "GBP"}

# Related/generalized titles used on the first broaden retry (drop seniority,
# then related titles). Kept small and deterministic.
_RELATED_TITLES: dict[str, list[str]] = {
    "data analyst": ["business analyst", "analytics", "data scientist"],
    "business analyst": ["data analyst", "analytics reporting"],
    "software engineer": ["developer", "software developer", "programmer"],
    "senior software engineer": ["software engineer", "developer", "programmer"],
    "data scientist": ["data analyst", "machine learning engineer"],
    "machine learning engineer": ["data scientist", "data analyst"],
    "product manager": ["program manager", "product owner"],
    "devops engineer": ["site reliability engineer", "platform engineer"],
    "frontend engineer": ["ui developer", "web developer"],
    "backend engineer": ["api developer", "software developer"],
}


def _is_vague(answer: str | None) -> bool:
    if not answer:
        return True
    return answer.strip().lower() in _VAGUE_ANSWERS


def _strips_seniority(role: str) -> str:
    """Return the role with seniority tokens removed ('Senior Data Analyst' -> 'Data Analyst')."""
    words = [w for w in role.split() if w.strip(".,").lower() not in _SENIORITY_WORDS]
    return " ".join(words).strip() or role


# ---------------------------------------------------------------------------
# parse_request
# ---------------------------------------------------------------------------

def parse_request(state: ScoutState) -> ScoutState:
    """Normalize the hiring request; decide ambiguous vs clear.

    Each clarifying question carries the request field it fills (role /
    location / seniority). LLM with Pydantic structured output (json_schema).
    On LLM failure, a rule-based fallback (missing role/location → clarify)
    is used; never crashes.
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
        "questions, each tagged with the request field it fills (role, location, "
        "or seniority). Extract any fields you already know into `normalized`. "
        "Ask about location before role only when location is missing and role "
        "is present."
    )
    ambiguous = not request.get("role") or not request.get("location")
    questions: list[dict] = []
    normalized: dict = {}
    try:
        out = llm.invoke(prompt)
        ambiguous = bool(getattr(out, "ambiguous", ambiguous))
        for q in getattr(out, "questions", []) or []:
            if isinstance(q, ClarifyingQuestion):
                questions.append({"field": q.field, "question": q.question})
            elif isinstance(q, dict):
                questions.append({"field": q.get("field", ""), "question": q.get("question", "")})
            else:
                questions.append({"field": "", "question": str(q)})
        questions = questions[:3]
        normalized = dict(getattr(out, "normalized", {}) or {})
    except Exception as exc:  # Gemini failure — state it clearly, never hide
        run_notes.append(f"Gemini parse_request failed: {exc}; using rule-based fallback.")
        if not request.get("location"):
            questions.append({"field": "location", "question": "What location?"})
        if not request.get("role"):
            questions.append({"field": "role", "question": "What job role are you hiring for?"})
        if not request.get("seniority") and len(questions) < 3:
            questions.append({"field": "seniority", "question": "What seniority level?"})
    merged = {**request, **normalized}
    return {
        "request": merged,
        "clarification_needed": ambiguous and bool(questions),
        "questions": questions,
        "run_notes": run_notes,
    }


# ---------------------------------------------------------------------------
# ask_user / apply_answers  (answers mapped by field, never by position)
# ---------------------------------------------------------------------------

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
    """Merge user answers into the request, keyed by the field each question
    fills. Answers are never mapped by position and never split on commas.

    Vague or skipped answers become explicit assumptions in run notes. Role and
    location are never left blank: a missing/vague answer substitutes a default
    and records the assumption so it shows up in the brief's run notes.
    """
    answers = list(state.get("answers", []))
    questions = list(state.get("questions", []))
    request = dict(state.get("request", {}))
    qa_pairs = list(state.get("qa_pairs", []))
    run_notes = list(state.get("run_notes", []))

    for i, q in enumerate(questions):
        field = q.get("field") if isinstance(q, dict) else None
        field = field or f"answer_{i}"
        qtext = q.get("question") if isinstance(q, dict) else str(q)
        ans = answers[i] if i < len(answers) else ""
        qa_pairs.append({"field": field, "question": qtext, "answer": ans})
        if _is_vague(ans):
            how = "skipped (no answer)" if ans == "" else f"vague answer {ans!r}"
            run_notes.append(
                f"Assumption: {how} to '{qtext}' ({field}); field left as-is."
            )
            continue
        request[field] = (ans or "").strip()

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


# ---------------------------------------------------------------------------
# plan_search
# ---------------------------------------------------------------------------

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
        "broaden_stage": 0,  # 0 = initial; incremented by broaden_query
    }
    return {"search_plan": plan}


# ---------------------------------------------------------------------------
# fetch_postings
# ---------------------------------------------------------------------------

def fetch_postings(state: ScoutState) -> ScoutState:
    """Gemini calls the real Adzuna @tool via bind_tools; Python paginates.

    Query/location are taken from the (possibly broadened) search plan, so the
    LLM really receives the broadened plan on retries. Never sends
    salary_period/include_salary_details.
    """
    plan = state.get("search_plan") or {}
    request = state.get("request") or {}
    query = (plan.get("query") or request.get("role") or "").strip().lower()
    location = (plan.get("location") or request.get("location") or "").strip().lower()
    country = plan.get("country") or os.getenv("ADZUNA_COUNTRY", "us")
    run_notes = list(state.get("run_notes", []))
    fetch_error: str | None = None
    postings: list[dict[str, Any]] = []

    if not query:
        fetch_error = "Blank role after assumptions; skipping fetch."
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
            # Always use the (possibly broadened) search-plan values, so every
            # retry genuinely sends a different search dictated by the plan.
            args["query"] = query
            args["location"] = location
            args["country"] = country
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


# ---------------------------------------------------------------------------
# filter_relevant
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# broaden_query  (broadens the search plan, never the original request)
# ---------------------------------------------------------------------------

def base_role(role: str) -> str:
    """The role with seniority tokens removed."""
    return _strips_seniority(role)


def broaden_query(state: ScoutState) -> ScoutState:
    """Broaden the search plan, not the original request.

    Each retry sends a *different* search:
      * stage 0 -> 1: drop seniority from the title; if the title has no
        seniority, substitute the first related/generalized title.
      * stage 1 -> 2: widen the location (city -> nationwide within the
        country) and move to the next related title.

    ``retry_count`` is incremented here and only here. The original ``request``
    is left untouched so the brief can report what was originally asked for.
    """
    plan = dict(state.get("search_plan") or {})
    request = state.get("request") or {}
    role = (request.get("role") or plan.get("query") or "").strip()
    location = (request.get("location") or plan.get("location") or "").strip()
    stage = int(plan.get("broaden_stage", 0))
    base = base_role(role)
    related = _RELATED_TITLES.get(role, [])

    if stage == 0:
        # First broaden: drop seniority; if unchanged, use related titles.
        if base != role:
            plan["query"] = base
            plan["title_variants"] = [base]
        elif related:
            plan["query"] = related[0]
            plan["title_variants"] = [role, related[0]]
        else:
            plan["query"] = role
            plan["title_variants"] = [role]
        plan["broaden_stage"] = 1
    else:
        # Second broaden: wider location + next related title.
        plan["location"] = ""  # nationwide within the chosen country
        if related and len(related) > 1:
            plan["query"] = related[1]
            plan["title_variants"] = [role] + related
        elif related:
            plan["query"] = related[0]
            plan["title_variants"] = [role, related[0]]
        plan["broaden_stage"] = 2

    return {
        "search_plan": plan,
        "search_broadened": True,
        "retry_count": stage + 1,
    }


# ---------------------------------------------------------------------------
# skills extraction via LLM (per batch), then Python merges variants
# ---------------------------------------------------------------------------

def _extract_skills(
    postings: list[dict[str, Any]],
    llm: Any,
    run_notes: list[str],
) -> list[list[str]]:
    """Ask the LLM to extract skills per posting, in batches of 100.

    Returns ``per_posting_skills`` aligned with ``postings``. On LLM failure
    the batch contributes empty skill lists; never crashes.
    """
    batch_size = 100
    batches = [
        postings[i : i + batch_size] for i in range(0, len(postings), batch_size)
    ]
    per_posting: list[list[str]] = []
    for batch in batches:
        if not batch:
            continue
        prompt = (
            "Extract job skills from each posting's description snippet. "
            "Return skills per posting in the SAME order as the input postings. "
            "Use short canonical skill names (e.g. python, sql, aws).\n\n"
            "Postings:\n"
        )
        for i, p in enumerate(batch):
            prompt += (
                f"\n[{i}] {p.get('title','')} | "
                f"{p.get('location', {}).get('display_name','')} | "
                f"{p.get('description','')[:1000]}"
            )
        try:
            out = structured_llm.invoke(prompt)
            got = list(getattr(out, "postings", []) or [])
            while len(got) < len(batch):
                got.append([])
            per_posting.extend(got[: len(batch)])
        except Exception as exc:  # LLM failure — degrade gracefully
            run_notes.append(
                f"Skills extraction failed for a batch of {len(batch)}: "
                f"{exc}; treating those postings as having no extracted skills."
            )
            per_posting.extend([[] for _ in batch])
    return per_posting


# ---------------------------------------------------------------------------
# analyze_postings  (all numbers in Python)
# ---------------------------------------------------------------------------

def _confidence_demand(n_relevant: int, n_employers: int) -> str:
    if n_relevant >= 30 and n_employers >= 4:
        return "High"
    if 10 <= n_relevant < 30 or 2 <= n_employers <= 3:
        return "Medium"
    return "Low"


def _confidence_pay(disclosing: int, n_relevant: int, spread_ratio: float | None) -> str:
    disclose_pct = disclosing / n_relevant * 100 if n_relevant else 0.0
    narrow = spread_ratio is not None and spread_ratio <= 3.0
    if disclosing >= 15 and disclose_pct >= 40 and narrow:
        return "High"
    if 5 <= disclosing < 15 or 20 <= disclose_pct < 40 or not narrow:
        return "Medium"
    return "Low"


def _confidence_skills(n_relevant: int, top3_share: float) -> str:
    if n_relevant >= 20 and top3_share >= 0.30:
        return "High"
    if 5 <= n_relevant < 20 or top3_share < 0.30:
        return "Medium"
    return "Low"


def analyze_postings(state: ScoutState) -> ScoutState:
    """Compute the Pydantic brief from the relevant postings — all numbers in
    Python. The LLM only extracts skills per batch and (via structured output)
    the skills schema; narrative summary is computed here deterministically.

    Sets `coverage_note` when continuing with fewer than 10 relevant postings
    after the max two broaden retries.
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
    pay = analysis.pay_stats(relevant)
    for assumption in pay.get("assumptions", []):
        run_notes.append(f"Assumption: {assumption}.")
    run_notes.append(
        "Assumption: skills counted from Adzuna description snippets only; "
        "counts undercount the real market."
    )
    currency_note = _COUNTRY_CURRENCY.get(country)
    if currency_note:
        run_notes.append(
            f"Assumption: one country = one currency ({country} -> {currency}); "
            f"not verified against Adzuna docs."
        )

    # Demand / recency / employers.
    recency = analysis.recency_pct(relevant)
    employers = analysis.top_employers(relevant)
    n_employers = len(employers)

    # Skills: LLM extracts per batch; Python merges variants, counts once/posting.
    skills_llm = model.get_llm(structured=BatchSkills)
    per_posting_skills = _extract_skills(relevant, skills_llm, run_notes)
    skills = analysis.merge_skills(per_posting_skills)
    top_skills = list(skills.keys())[:10]
    top3_share = 0.0
    if n_relevant and skills:
        top3_share = sum(list(skills.values())[:3]) / n_relevant

    # Confidence levels (Python thresholds from PLAN.md).
    # Recompute disclosing count (pay_stats only exposes the rate, not the count).
    disclosing = sum(
        1 for p in relevant if tools._has_actual_salary(p)
        and analysis.salary_midpoint(p.get("salary_min"), p.get("salary_max")) is not None
    )
    salaries_mid = [
        analysis.salary_midpoint(p.get("salary_min"), p.get("salary_max"))
        for p in relevant
        if tools._has_actual_salary(p)
    ]
    salaries_mid = [s for s in salaries_mid if s is not None]
    spread_ratio = None
    if salaries_mid:
        spread_ratio = max(salaries_mid) / min(salaries_mid) if min(salaries_mid) else None

    insights = [
        Insight(
            title="Demand volume",
            text=(f"{n_relevant} relevant posting(s) found across "
                  f"{n_employers} distinct employer(s)."),
            confidence=_confidence_demand(n_relevant, n_employers),
            posting_count=n_relevant,
        ),
        Insight(
            title="Pay disclosure",
            text=(f"{disclosing} of {n_relevant} relevant posting(s) disclose "
                  f"actual pay ({pay['disclosing_pct']}%)."),
            confidence=_confidence_pay(disclosing, n_relevant, spread_ratio),
            posting_count=disclosing,
        ),
        Insight(
            title="Skills signal",
            text=(f"{len(skills)} distinct skill(s) identified across postings; "
                  f"counted once per posting, spelling variants merged."),
            confidence=_confidence_skills(n_relevant, top3_share),
            posting_count=n_relevant,
        ),
        Insight(
            title="Recency",
            text=f"{recency}% of relevant postings were posted within the last 14 days.",
            confidence=_confidence_demand(n_relevant, n_employers),
            posting_count=n_relevant,
        ),
    ]

    # Hiring outlook — hard-coded in Python; two signals only.
    adzuna_total = int(plan.get("adzuna_total_count") or 0)
    high_demand = adzuna_total >= 200
    role_text = (
        f"{(request.get('role') or '')} {(plan.get('query') or '')} "
        f"{' '.join(plan.get('title_variants') or [])}"
    ).lower()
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
        f"Adzuna total count {adzuna_total} "
        f"({'high' if high_demand else 'not high'} demand) and role "
        f"{'is' if specialised else 'is not'} specialised "
        f"(senior/lead tokens)."
    )

    # Recommendations (computed in Python).
    job_title = (request.get("role") or plan.get("query") or "the role").title()
    if pay["median"] is not None:
        lo = pay["middle_50"][0]
        hi = pay["middle_50"][1]
        salary_band = (
            f"{currency} {lo:,.0f} - {hi:,.0f} per year (median {currency} {pay['median']:,.0f})"
            if lo is not None and hi is not None
            else f"{currency} {pay['median']:,.0f} per year median"
        )
    else:
        salary_band = f"{currency}: no reliable pay data (too few postings disclosing actual salary)."

    # Summary (2-3 sentences), computed in Python.
    summary = (
        f"The market for {job_title} in {request.get('location') or location} "
        f"shows {n_relevant} relevant posting(s) out of {len(postings)} fetched. "
        f"{'Pay data is limited.' if disclosing < 5 else f'The median salary is about {currency} {pay["median"]:,.0f} per year.'} "
        f"Hiring outlook: {outlook}."
    )

    brief = Brief(
        summary=summary,
        insights=insights,
        demand=Demand(
            relevant_postings=n_relevant,
            fetched_total=len(postings),
            recency_pct=recency,
            top_employers=employers,
        ),
        pay=Pay(
            median=pay["median"],
            middle_50=pay["middle_50"],
            disclosing_pct=pay["disclosing_pct"],
            currency=currency,
            period="annual",
        ),
        skills=skills,
        recommendations=Recommendations(
            job_title=job_title,
            salary_band=salary_band,
            top_skills=top_skills,
        ),
        hiring_outlook=HiringOutlook(label=outlook, reason=outlook_reason),
        run_notes=run_notes,
    )

    return {
        "brief": brief.model_dump(),
        "run_notes": run_notes,
        "coverage_note": coverage_note,
    }


# ---------------------------------------------------------------------------
# write_brief  (JSON + Markdown)
# ---------------------------------------------------------------------------

def _brief_markdown(brief: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Talent Market Brief\n")
    lines.append("## Summary\n")
    lines.append(brief.get("summary", "") + "\n")
    lines.append("## Insights\n")
    for ins in brief.get("insights", []) or []:
        lines.append(
            f"- **{ins.get('title')}** (confidence: {ins.get('confidence')}, "
            f"postings: {ins.get('posting_count')}): {ins.get('text')}"
        )
    lines.append("\n## Demand\n")
    d = brief.get("demand", {}) or {}
    lines.append(f"- Relevant postings: {d.get('relevant_postings')}")
    lines.append(f"- Fetched total: {d.get('fetched_total')}")
    lines.append(f"- Recency (posted within 14 days): {d.get('recency_pct')}%")
    lines.append("- Top employers: " + ", ".join(
        f"{e.get('employer')} ({e.get('count')})" for e in (d.get("top_employers") or [])
    ) or "none")
    lines.append("\n## Pay\n")
    pay = brief.get("pay", {}) or {}
    lines.append(f"- Median: {pay.get('median')}")
    lines.append(f"- Middle 50% (q1-q3): {pay.get('middle_50')}")
    lines.append(f"- % of postings disclosing pay: {pay.get('disclosing_pct')}%")
    lines.append(f"- Currency: {pay.get('currency')}")
    lines.append(f"- Period: {pay.get('period')}")
    lines.append("\n## Skills (counted once per posting, variants merged)\n")
    for skill, count in (brief.get("skills") or {}).items():
        lines.append(f"- {skill}: {count}")
    lines.append("\n## Recommendations\n")
    rec = brief.get("recommendations", {}) or {}
    lines.append(f"- Job title: {rec.get('job_title')}")
    lines.append(f"- Salary band: {rec.get('salary_band')}")
    lines.append("- Top skills: " + ", ".join(rec.get("top_skills") or []))
    lines.append("\n## Hiring Outlook\n")
    ho = brief.get("hiring_outlook", {}) or {}
    lines.append(f"- {ho.get('label')} — {ho.get('reason')}")
    lines.append("\n## Run Notes\n")
    for note in brief.get("run_notes", []) or []:
        lines.append(f"- {note}")
    lines.append("\n")
    return "\n".join(lines)


def write_brief(state: ScoutState) -> ScoutState:
    """Serialize the Pydantic brief to JSON and Markdown under outputs/.

    File names include ``run_id`` so runs don't clobber each other. Never
    crashes on a file-write error; the failure is recorded in run notes.
    """
    brief = state.get("brief")
    run_id = state.get("run_id", "scout-run")
    run_notes = list(state.get("run_notes", []))
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"brief_{run_id}.json"
    md_path = out_dir / f"brief_{run_id}.md"
    paths = {"json": None, "md": None}
    try:
        json_path.write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(_brief_markdown(brief), encoding="utf-8")
        paths = {"json": str(json_path.resolve()), "md": str(md_path.resolve())}
    except Exception as exc:  # file-write error — record, never crash
        run_notes.append(f"write_brief error: {exc}; brief not written to disk.")
    return {"output_paths": paths, "run_notes": run_notes}
