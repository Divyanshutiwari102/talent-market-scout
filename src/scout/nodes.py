"""Graph nodes: parse_request, ask_user, apply_answers, plan_search, fetch_postings,
filter_relevant, broaden_query, analyze_postings, write_brief."""

from __future__ import annotations

import os
import re
from typing import Any
from langchain_core.messages import HumanMessage
from langgraph.types import interrupt
from . import model, tools, analysis
from .analysis import COUNTRY_CURRENCY
from .state import ClarifyingQuestion, ParseRequestOut, ScoutState
from .titles import (  # noqa: F401
    SENIOR_LEVEL,
    _JOB_NOUNS,
    _RELATED_TITLES,
    _SENIORITY_WORDS,
    _VAGUE_ANSWERS,
    _extract_noun,
    _has_job_noun,
    _is_vague,
    _merge_role,
    _merge_variants,
    _shorten_title,
    _strips_seniority,
    _title_matches,
    _title_words,
    base_role,
)
from .brief import (  # noqa: F401
    _brief_markdown,
    _confidence_demand,
    _confidence_pay,
    _confidence_skills,
    _extract_skills,
    analyze_postings,
    write_brief,
)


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
        "is too vague (e.g. just 'Engineer'). Seniority, remote_on_site and currency are optional: if only these are missing, the request is NOT ambiguous. If ambiguous, draft 1-3 clarifying "
        "questions, each tagged with the request field it fills (role, location, "
        "or seniority). Extract any fields you already know into `normalized`, "
        "using only these keys: role, location, seniority, remote_on_site, "
        "currency, country (two-letter code such as in, us, gb). "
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
        extracted = getattr(out, "normalized", None)
        if hasattr(extracted, "model_dump"):
            extracted = extracted.model_dump(exclude_none=True)
        normalized = {k: v for k, v in (extracted or {}).items() if v}
    except Exception as exc:  # Gemini failure — state it clearly, never hide
        # Rule-based read of "Role, Location" so a clear request still runs.
        parts = [x.strip() for x in str(request.get("raw") or "").split(",")]
        if len(parts) >= 2 and len(parts[0].split()) >= 2 and parts[1]:
            request.setdefault("role", parts[0])
            request.setdefault("location", parts[1])
            ambiguous = False
        else:
            ambiguous = True
        run_notes.append(f"Gemini parse_request failed: {exc}; using rule-based fallback.")
        if not request.get("location"):
            questions.append({"field": "location", "question": "What location?"})
        if not request.get("role"):
            questions.append({"field": "role", "question": "What job role are you hiring for?"})
        if ambiguous and not request.get("seniority") and len(questions) < 3:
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
    original_role = request.get("role", "")
    if not original_role:
        # The LLM may have left a vague role (e.g. just "Engineer") for the
        # clarifying question, so the parsed role is empty. Recover the role
        # noun from the raw request so a noun-less answer like "Software"
        # keeps it: "Engineer, Texas" + "Software" -> "Software Engineer".
        original_role = (request.get("raw") or "").split(",")[0].strip()

    for i, q in enumerate(questions):
        field = q.get("field") if isinstance(q, dict) else None
        field = field or f"answer_{i}"
        qtext = q.get("question") if isinstance(q, dict) else str(q)
        ans = answers[i] if i < len(answers) else ""
        qa_pairs.append({"field": field, "question": qtext, "answer": ans})
        run_notes.append(f"Q: {qtext} — A: {ans or '(no answer given)'}")
        if _is_vague(ans):
            how = "skipped (no answer)" if ans == "" else f"vague answer {ans!r}"
            run_notes.append(
                f"Assumption: {how} to '{qtext}' ({field}); field left as-is."
            )
            continue
        if field == "role":
            # Merge the answer with the original request role so a noun-less
            # answer like "Software" keeps the original noun: "Software Engineer".
            ans = _merge_role(ans, original_role)
        request[field] = (ans or "").strip()

    # Never send "unspecified" or an empty title to Adzuna: if the role is still
    # empty after the answers, recover it from the raw request (text before the
    # first comma) and record the assumption instead of sending "unspecified".
    if not request.get("role"):
        if original_role:
            request["role"] = original_role
            run_notes.append(
                f"Assumption: role was never specified; using '{original_role}' "
                f"from the original request so the search can still run."
            )
        else:
            request["role"] = "unspecified"
            run_notes.append(
                "Assumption: role was never specified and no role could be "
                "recovered from the request; defaulting to 'unspecified'."
            )
    if not request.get("location"):
        request["location"] = "unspecified"
        run_notes.append(
            "Assumption: location was never specified; defaulting to "
            "'unspecified' so the search can still run."
        )

    return {
        "request": request,
        "qa_pairs": qa_pairs,
        "run_notes": run_notes,
        "questions": [],
    }


# Place words used to pick the Adzuna country. Matched as whole words.
_COUNTRY_WORDS: dict[str, tuple[str, ...]] = {
    "in": ("india", "bangalore", "bengaluru", "mumbai", "delhi", "pune",
           "hyderabad", "chennai", "kolkata", "gurgaon", "gurugram", "noida",
           "ahmedabad", "jaipur", "kochi", "indore", "chandigarh", "patna",
           "lucknow", "nagpur", "coimbatore"),
    "us": ("us", "usa", "united states", "texas", "california", "new york",
           "austin", "dallas", "houston", "seattle", "boston", "chicago",
           "san francisco"),
    "gb": ("uk", "united kingdom", "england", "london", "manchester"),
    "au": ("australia", "sydney", "melbourne"),
    "ca": ("canada", "toronto", "vancouver"),
    "de": ("germany", "berlin", "munich", "hamburg"),
    "fr": ("france", "paris", "lyon"),
    "nl": ("netherlands", "amsterdam", "rotterdam"),
    "sg": ("singapore",),
}
# Locations that mean "do not filter by place".
_NO_PLACE = {"", "unspecified", "remote", "anywhere", "india", "us", "usa",
             "united states", "uk", "united kingdom", "australia", "canada",
             "germany", "france", "netherlands", "singapore"}


def _country_for(location: str, hint: str = "") -> str | None:
    """Country code from the place name, else the model's hint, else None."""
    text = " " + " ".join(re.findall(r"[a-z]+", location.lower())) + " "
    for code, words in _COUNTRY_WORDS.items():
        if any(f" {w} " in text for w in words):
            return code
    hint = (hint or "").strip().lower()
    return hint if hint in _COUNTRY_WORDS else None


# ---------------------------------------------------------------------------
# plan_search
# ---------------------------------------------------------------------------

def plan_search(state: ScoutState) -> ScoutState:
    """Choose country, title variants, location, page caps (ADZUNA_MAX_PAGES=1)."""
    request = state.get("request") or {}
    role = (request.get("role") or "").strip()
    location = (request.get("location") or "").strip()
    seniority = (request.get("seniority") or "").strip()
    run_notes = list(state.get("run_notes", []))
    country = _country_for(location, str(request.get("country") or ""))
    hint = str(request.get("country") or "").strip().lower()
    hint = {"uk": "gb"}.get(hint, hint)
    unsupported = country is None and len(hint) == 2 and hint not in COUNTRY_CURRENCY
    if country is None:
        country = os.getenv("ADZUNA_COUNTRY", "us")
        if not unsupported:
            run_notes.append(
                f"Assumption: could not tell the country for '{location}'; searched "
                f"{analysis.country_name(country)}."
            )
    if location.lower() in _NO_PLACE:
        if location.lower() in ("remote", "unspecified", "anywhere"):
            run_notes.append(
                f"Assumption: location '{location}' is not a place, so the whole "
                "country was searched."
            )
        location = ""
    if request.get("remote_on_site"):
        run_notes.append(
            f"Note: the '{request['remote_on_site']}' preference was not used "
            "as a search filter."
        )
    wanted = str(request.get("currency") or "").upper()
    if wanted and wanted != analysis.currency_for(country):
        run_notes.append(
            f"Note: {wanted} was requested, but pay is shown in "
            f"{analysis.currency_for(country)}; no currency conversion is done."
        )
    # Seniority goes into the Adzuna query so the search itself is seniority-aware.
    query = f"{seniority} {role}".strip() if seniority else role
    plan = {
        "country": country,
        "unsupported": unsupported,
        "query": query,
        "location": location,
        "title_variants": [query],
        "max_pages": int(os.getenv("ADZUNA_MAX_PAGES", "1")),
        "broaden_stage": 0,  # 0 = initial; incremented by broaden_query
        # Every (title, location) combo actually sent to Adzuna, so broadening
        # never repeats an earlier search.
        "searched_combos": [[query.lower(), location.lower()]],
    }
    plan["max_days_old"] = tools.max_days_old()
    plan["target_count"] = min(plan["max_pages"] * tools.RESULTS_PER_PAGE, tools.TARGET_COUNT)
    run_notes.append(
        f"Search plan: postings from the last {plan['max_days_old']} days, "
        f"target up to {plan['target_count']} per title."
    )
    return {"search_plan": plan, "run_notes": run_notes}


# ---------------------------------------------------------------------------
# fetch_postings
# ---------------------------------------------------------------------------

def fetch_postings(state: ScoutState) -> ScoutState:
    """Gemini calls the real Adzuna @tool via bind_tools; Python paginates.

    Query/location are taken from the (possibly broadened) search plan, so the
    LLM really receives the broadened plan on retries. Never sends
    salary_period/include_salary_details.

    Postings ACCUMULATE across fetches instead of replacing earlier ones: the
    postings already in state are kept, newly fetched ones are appended, and
    the combined list is deduplicated (by redirect_url, then title+company+
    location). Every posting fetched while the plan is broadened is flagged so
    the brief can say how many postings came from the original title vs.
    broadened searches.
    """
    plan = state.get("search_plan") or {}
    request = state.get("request") or {}
    query = (plan.get("query") or request.get("role") or "").strip().lower()
    # An explicitly empty plan location means "whole country"; only fall back to
    # the request location when the plan has no location key at all.
    location = plan.get("location", request.get("location") or "")
    location = str(location).strip().lower()
    country = plan.get("country") or os.getenv("ADZUNA_COUNTRY", "us")
    run_notes = list(state.get("run_notes", []))
    fetch_error: str | None = None
    if plan.get("unsupported"):
        fetch_error = "Job data for this location is not supported yet; no search was run."
        if fetch_error not in run_notes:
            run_notes.append(fetch_error)
        return {"postings": state.get("postings") or [], "fetch_error": fetch_error,
                "run_notes": run_notes}
    existing = list(state.get("postings") or [])
    new_postings: list[dict[str, Any]] = []

    if not query:
        fetch_error = "Blank role after assumptions; skipping fetch."
        run_notes.append(fetch_error)
        return {
            "postings": existing,
            "from_original_title": sum(1 for p in existing if not p.get("_broadened")),
            "from_broadened": sum(1 for p in existing if p.get("_broadened")),
            "fetch_error": fetch_error,
            "run_notes": run_notes,
        }

    run_notes.append(
        f"Adzuna search sent: country={country}, title={query!r}, location={location!r}"
        + (" (broadened retry)" if int(plan.get("broaden_stage", 0)) > 0 else "")
    )
    llm = model.get_llm(tools=[tools.adzuna_search])
    pages_fetched = 0
    adzuna_count = 0
    broadened = int(plan.get("broaden_stage", 0)) > 0
    used = [query]
    try:
        result = llm.invoke([
            HumanMessage(
                content=(
                    "Use the adzuna_search tool to find "
                    f"{query} jobs in {location}, country {country}. "
                    "Call it once with that title. You may call it up to 2 more times with "
                    "other common wordings of the SAME job (not a different job). "
                    "Pass the query and location already lowercased and trimmed."
                )
            )
        ])
        tool_calls = getattr(result, "tool_calls", None) or []
        if not tool_calls:
            run_notes.append("Gemini did not call the Adzuna tool; no postings fetched.")
        calls = [tc for tc in tool_calls if tc.get("name") == "adzuna_search"]
        for tc in calls:
            wording = str((tc.get("args") or {}).get("query") or "").strip().lower()
            # Accept a model wording only if it shares a word with the planned title.
            if not broadened and wording and wording not in used and len(used) < 3 \
                    and set(wording.split()) & set(query.split()):
                used.append(wording)
        for i, title in enumerate(used if calls else []):
            model.count_adzuna_tool_call()
            tool_out = tools.adzuna_search.invoke(
                {"query": title, "location": location, "country": country}
            )
            if tool_out.get("partial_error"):
                run_notes.append(
                    f"Some result pages could not be fetched: {tool_out['partial_error']}"
                )
            fetched = tool_out.get("results", []) or []
            for p in fetched:  # flag the source before dedupe (first fetch wins)
                p["_broadened"] = broadened
            new_postings.extend(fetched)
            pages_fetched += int(tool_out.get("pages_fetched", 0) or 0)
            if i == 0:  # demand estimate uses the planned title's count only
                adzuna_count = int(tool_out.get("count", 0) or 0)
        if calls and len(used) > 1:
            run_notes.append(f"Model also searched these wordings: {', '.join(used[1:])}.")
    except Exception as exc:  # Adzuna/Gemini error — record, never crash
        fetch_error = tools.redact(exc)
        run_notes.append(f"fetch_postings error: {fetch_error}")

    combined = existing + new_postings
    deduped = tools._dedupe(combined)
    n_original = sum(1 for p in deduped if not p.get("_broadened"))
    n_broadened = sum(1 for p in deduped if p.get("_broadened"))
    # The hiring outlook reports the ORIGINAL search's Adzuna total count, so
    # broadened retries never overwrite it (see PLAN.md section 7).
    if "adzuna_total_count" in plan:
        total_count_value = int(plan.get("adzuna_total_count") or 0)
    else:
        total_count_value = adzuna_count
    updated_plan = {
        **plan,
        "title_variants": _merge_variants(plan.get("title_variants") or [], *used),
        "adzuna_total_count": total_count_value,
        "from_original_title": n_original,
        "from_broadened": n_broadened,
    }
    return {
        "postings": deduped,
        "from_original_title": n_original,
        "from_broadened": n_broadened,
        "search_plan": updated_plan,
        "fetch_error": fetch_error,
        "run_notes": run_notes + (
            [f"Adzuna returned {len(new_postings)} new posting(s) across "
             f"{pages_fetched} page(s); "
             f"{len(deduped)} unique deduped in total (Adzuna total count "
             f"{adzuna_count})."]
            if pages_fetched or new_postings else []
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

    relevant = [
        p for p in postings
        if any(_title_matches(v, p.get("title") or "") for v in variants)
    ]
    return {"relevant_postings": relevant}


def broaden_query(state: ScoutState) -> ScoutState:
    """Broaden the search plan, not the original request.

    Every retry sends a *different* search — never the same title + location
    twice:

      * stage 0 -> 1 (retry 1): keep the title, widen the location to the
        whole country.
      * stage 1 -> 2 (retry 2): keep the whole country, switch to a shorter
        or related title.

    ``searched_combos`` tracks every (title, location) already sent to Adzuna
    so a retry never repeats an earlier search. ``retry_count`` is incremented
    here and only here. The original ``request`` is left untouched so the
    brief can report what was originally asked for.
    """
    plan = dict(state.get("search_plan") or {})
    request = state.get("request") or {}
    request_role = (request.get("role") or "").strip()
    query = (plan.get("query") or "").strip()
    base = base_role(query)
    location = (plan.get("location") or request.get("location") or "").strip()
    stage = int(plan.get("broaden_stage", 0))
    run_notes = list(state.get("run_notes", []))

    # Combos already sent to Adzuna: [[title, location], ...]
    searched = [tuple(c) for c in (plan.get("searched_combos") or [])]

    def _is_new(combo):
        return combo not in searched

    # Number of broadened searches actually performed (retries that sent a new
    # search to Adzuna). Only incremented when a *new* title + location combo
    # is queued, so it always reflects the real number of broadened searches.
    retries_done = stage
    exhausted = False

    if stage == 0:
        # Retry 1: widen to the whole country. Drop seniority from the title if
        # present (so "senior data analyst" -> "data analyst"); otherwise keep
        # the title unchanged. Never repeat an earlier title + location combo.
        new_query = base if base != query else query
        new_location = ""
        changed_title = new_query != query
        changed_location = new_location != location
        if _is_new((new_query, new_location)):
            plan["query"] = new_query
            plan["location"] = new_location
            plan["title_variants"] = _merge_variants(
                plan.get("title_variants") or [], new_query
            )
            bits = []
            if changed_title:
                bits.append(f"dropped seniority, title '{query}' -> '{new_query}'")
            if changed_location:
                bits.append(
                    f"widened location from '{location or 'unspecified'}' "
                    "to the whole country"
                )
            run_notes.append("Broadening (retry 1): " + " and ".join(bits) + ".")
            searched.append((new_query, new_location))
            plan["broaden_stage"] = 1
            retries_done = 1
        else:
            exhausted = True
            run_notes.append(
                "Broadening (retry 1): title + whole country already searched; "
                "no new combo to try, ending broadened retries "
                f"({retries_done} broadened search(es) performed)."
            )
    else:
        # Retry 2: shorter or related title, whole country.
        new_location = ""
        new_query = query
        changed = False
        related = _RELATED_TITLES.get(request_role or query, [])
        for cand in related:
            if cand.lower() != query.lower() and _is_new((cand, new_location)):
                new_query = cand
                changed = True
                break
        if not changed:
            shorter = _shorten_title(query)
            if shorter and shorter.lower() != query.lower() and _is_new(
                (shorter, new_location)
            ):
                new_query = shorter
                changed = True
        if changed:
            plan["query"] = new_query
            plan["location"] = new_location
            plan["title_variants"] = _merge_variants(
                plan.get("title_variants") or [], new_query
            )
            run_notes.append(
                "Broadening (retry 2): tried a related/shorter title "
                f"'{new_query}' (was '{query}'), location stays the whole country."
            )
            searched.append((new_query, new_location))
            plan["broaden_stage"] = 2
            retries_done = 2
        else:
            exhausted = True
            run_notes.append(
                "Broadening (retry 2): no different title or whole-country "
                f"combo left to try, ending broadened retries "
                f"({retries_done} broadened search(es) performed)."
            )

    plan["searched_combos"] = [list(c) for c in searched]
    plan["broaden_exhausted"] = exhausted

    return {
        "search_plan": plan,
        "search_broadened": True,
        "retry_count": retries_done,
        "run_notes": run_notes,
    }

