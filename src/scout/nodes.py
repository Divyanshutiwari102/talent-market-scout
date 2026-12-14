"""Graph nodes: parse_request, ask_user, apply_answers, plan_search, fetch_postings,
filter_relevant, broaden_query, analyze_postings, write_brief."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from . import model, tools, analysis
from .analysis import COUNTRY_CURRENCY, format_money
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
    NarrativeOut,
)

_VAGUE_ANSWERS = {"any", "not sure", "unsure", "idk", "whatever", "anything", "none", "-", ""}

# Seniority tokens dropped when broadening a job title.
_SENIORITY_WORDS = {"senior", "lead", "junior", "jr", "jr.", "staff", "principal"}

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


# Job nouns: an answer that already contains one is used as a full title.
# Seniority tokens (senior/lead/staff/principal/junior) are NOT job nouns.
_JOB_NOUNS: set[str] = {
    "engineer", "analyst", "developer", "scientist", "manager", "designer",
    "architect", "consultant", "specialist", "administrator", "assistant",
    "director", "officer", "representative", "coordinator",
    "technician", "advisor",
}

# Senior-level tokens: only these count as senior-level for the outlook.
SENIOR_LEVEL: set[str] = {"senior", "lead", "staff", "principal"}


def _has_job_noun(text: str) -> bool:
    return any(
        word.strip(".,").lower() in _JOB_NOUNS
        for word in (text or "").split()
    )


def _extract_noun(text: str) -> str | None:
    for word in (text or "").split():
        w = word.strip(".,")
        if w.lower() in _JOB_NOUNS:
            return w
    return None


def _merge_role(answer: str, original_role: str) -> str:
    """Merge a role answer into the original request role.

    A full title (contains a job noun) is used as-is. If the answer has no job
    noun, keep the noun from the original request so "Engineer" + "Software"
    becomes "Software Engineer".
    """
    answer = (answer or "").strip()
    original_role = (original_role or "").strip()
    if not answer:
        return original_role
    if _has_job_noun(answer):
        return answer
    noun = _extract_noun(original_role)
    if noun:
        return f"{answer} {noun}".strip()
    return answer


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
}
# Locations that mean "do not filter by place".
_NO_PLACE = {"", "unspecified", "remote", "anywhere", "india", "us", "usa",
             "united states", "uk", "united kingdom", "australia", "canada"}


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
    if country is None:
        country = os.getenv("ADZUNA_COUNTRY", "us")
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


# ---------------------------------------------------------------------------
# filter_relevant
# ---------------------------------------------------------------------------

def _title_words(title: str) -> set[str]:
    """Lowercase words of a title with common spellings unified."""
    text = title.lower()
    text = re.sub(r"\bsr\b\.?", "senior", text)
    text = re.sub(r"\bjr\b\.?", "junior", text)
    text = re.sub(r"\b(front|back)[ -]end\b", r"\1end", text)
    return {w.rstrip("s") if len(w) > 3 else w
            for w in re.findall(r"[a-z0-9+#.]*[a-z0-9+#]", text)}


def _title_matches(variant: str, title: str) -> bool:
    """True when the posting title is the searched role (or a close form).

    All role words of the variant must be in the title, or the title must be a
    shorter form of the variant ("Analyst"). A senior-level search only keeps
    senior-level titles; a junior search drops senior ones.
    """
    senior = _title_words(" ".join(SENIOR_LEVEL))
    levels = senior | {"junior"}
    wanted, got = _title_words(variant), _title_words(title)
    core = wanted - levels
    level = wanted & levels
    if not core or not got:
        return False
    if level & senior and not got & senior:
        return False
    if "junior" in level and got & senior:
        return False
    if core <= got:
        return True
    return got <= core and bool(got & _title_words(" ".join(_JOB_NOUNS)))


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


# ---------------------------------------------------------------------------
# broaden_query  (broadens the search plan, never the original request)
# ---------------------------------------------------------------------------

def base_role(role: str) -> str:
    """The role with seniority tokens removed."""
    return _strips_seniority(role)


def _shorten_title(title: str) -> str | None:
    """Return a shorter form of a multi-word title by dropping the leading word.

    'quantum computing engineer' -> 'computing engineer'. Returns None for
    single-word titles that cannot be shortened.
    """
    words = [w for w in (title or "").split() if w.strip()]
    if len(words) <= 1:
        return None
    return " ".join(words[1:])


def _merge_variants(existing: list[str], *additions: str) -> list[str]:
    """Merge new title variants into the ones searched so far, deduped.

    The original title is never dropped: every variant searched at any stage
    stays in the list so filter_relevant can match postings from every title
    searched so far.
    """
    merged: list[str] = []
    seen: set[str] = set()
    for v in [*existing, *additions]:
        v = str(v).strip().lower()
        if v and v not in seen:
            seen.add(v)
            merged.append(v)
    return merged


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
            out = llm.invoke(prompt)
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
    if n_relevant < 10:
        return "Low"
    if n_relevant >= 30 and n_employers >= 4:
        return "High"
    return "Medium"


def _confidence_pay(disclosing: int, n_relevant: int, spread_ratio: float | None) -> str:
    disclose_pct = disclosing / n_relevant * 100 if n_relevant else 0.0
    if disclosing < 5:
        return "Low"
    narrow = spread_ratio is not None and spread_ratio <= 3.0
    if disclosing >= 15 and disclose_pct >= 40 and narrow:
        return "High"
    return "Medium"


def _confidence_skills(n_relevant: int, top_share: float) -> str:
    """High only when there is volume and the top skill covers >= 30%.

    A top skill under 30% of postings lowers confidence to Medium — the
    market is not converging on a clear skill set. A top skill under 10% of
    postings means the signal is too weak to rank skills at all -> Low.
    """
    if n_relevant < 5:
        return "Low"
    if n_relevant >= 20 and top_share >= 0.30:
        return "High"
    if top_share < 0.10:
        return "Low"
    if 5 <= n_relevant < 20 or top_share < 0.30:
        return "Medium"
    return "Low"


def analyze_postings(state: ScoutState) -> ScoutState:
    """Compute the Pydantic brief from the relevant postings — all numbers in
    Python. The LLM only extracts skills per batch and makes ONE structured
    call (NarrativeOut) for the summary + 3-4 insights: Python passes all
    numbers as facts, the model writes only narrative title/text, and Python
    sets confidence + posting_count on every insight. If that call fails, the
    Python template is used instead and the failure is noted in run notes.

    Sets `coverage_note` when continuing with fewer than 10 relevant postings
    after the max two broaden retries.
    """
    relevant = state.get("relevant_postings") or []
    postings = state.get("postings") or []
    run_notes = list(state.get("run_notes", []))
    plan = state.get("search_plan") or {}
    request = state.get("request") or {}
    country = str(plan.get("country") or os.getenv("ADZUNA_COUNTRY", "us")).lower()
    currency = analysis.currency_for(country)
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

    # Attribution is computed from the RELEVANT postings so that
    # from_original_title + from_broadened always equals relevant_postings.
    n_original = sum(1 for p in relevant if not p.get("_broadened"))
    n_broadened = sum(1 for p in relevant if p.get("_broadened"))
    run_notes.append(
        f"Postings analysed: {n_relevant} relevant postings — {n_original} from "
        f"the original title search and {n_broadened} added by broadened searches."
    )

    # Pay statistics — actual (non-predicted) salaries only, computed in Python.
    pay = analysis.pay_stats(relevant, country=country)
    currency = pay["currency"]
    for assumption in pay.get("assumptions", []):
        run_notes.append(f"Assumption: {assumption}.")
    if pay.get("excluded_low_count"):
        run_notes.append(
            f"Assumption: {pay['excluded_low_count']} posting(s) below the "
            f"{analysis.country_name(country)} floor of "
            f"{pay['floor']:,.0f} {currency}/year were "
            f"excluded from pay statistics (Adzuna salaries are treated as "
            f"annual — a currency-blind hourly/monthly guess is never made)."
        )
    run_notes.append(
        "Assumption: skills counted from Adzuna description snippets only; "
        "counts undercount the real market."
    )
    run_notes.append("Assumption: only full-time postings were searched.")
    run_notes.append(
        f"Assumption: this brief uses one currency per country ({currency} "
        f"for {analysis.country_name(country)}); that mapping is not verified "
        f"against Adzuna docs."
    )

    # Demand / recency / employers.
    recency = analysis.recency_pct(relevant)
    employers = analysis.top_employers(relevant)
    # Distinct employer count is computed separately: top_employers() only
    # returns the top 5, so len(employers) would under-count distinct employers.
    distinct_employers = {
        (p.get("company", {}).get("display_name") or "unknown").strip()
        for p in relevant
    }
    n_distinct_employers = len(distinct_employers)
    n_employers = n_distinct_employers
    top_employer_share = (
        employers[0]["count"] / n_relevant if employers and n_relevant else 0.0
    )
    # An employer with over a quarter of postings skews the market read; the
    # brief says so explicitly in the summary and the skills insight.
    skewed = bool(employers) and top_employer_share > 0.25
    skewed_employer = employers[0]["employer"] if skewed else None

    # Skills: LLM extracts per batch; Python merges variants, counts once/posting.
    # With no postings there is nothing to extract — skip the model entirely.
    if n_relevant > 0:
        skills_llm = model.get_llm(structured=BatchSkills)
        per_posting_skills = _extract_skills(relevant, skills_llm, run_notes)
        skills = analysis.merge_skills(per_posting_skills)
        if not skills:
            run_notes.append(
                "Assumption: no skills were extracted from the description snippets "
                "(skills extraction returned nothing for every posting); the skills "
                "section is left empty in the brief - not a market signal."
            )
    else:
        skills = {}
        run_notes.append(
            "Assumption: no postings were found, so no skills were extracted."
        )
    # Recommend only skills found in at least 3 postings.
    top_skills = [skill for skill, count in skills.items() if count >= 3][:10]
    top_share = 0.0
    thin_skills = False
    if n_relevant and skills:
        top_share = max(skills.values()) / n_relevant
    # Skills insight wording: when the top skill is under 10% of postings the
    # signal is too weak to rank skills (confidence is Low for that case too).
    if top_share < 0.10 and skills:
        top_skills = []
        _lead_skill = max(skills, key=skills.get)
        skills_comment = (
            f"the top skill ({_lead_skill}) appears in under 10% of postings — "
            f"the signal is too weak to rank skills."
        )
    elif skills and n_relevant >= 20 and max(skills.values()) < 5:
        top_skills = []
        _lead_skill = max(skills, key=skills.get)
        skills_comment = (
            f"the top skill ({_lead_skill}) appears in only {skills[_lead_skill]} "
            f"postings — the signal is too weak to rank skills."
        )
        thin_skills = True
    elif top_skills:
        skills_comment = f"screen for {', '.join(top_skills[:5])}."
    else:
        skills_comment = "no single skill appears in at least 3 postings."

    # Confidence levels (Python thresholds from PLAN.md).
    disclosing = pay["disclosing"]
    # Spread = q3 / q1, so a single outlier salary cannot lower confidence.
    q1, q3 = pay["middle_50"]
    spread_ratio = q3 / q1 if q1 and q3 else None

    # Hiring outlook — hard-coded in Python; two signals only.
    adzuna_total = int(plan.get("adzuna_total_count") or 0)
    # Adzuna matches keywords anywhere in a posting, so scale its raw count by the
    # share of checked postings that really are the searched role.
    matching_estimate = (
        round(adzuna_total * min(n_relevant / len(postings), 1.0)) if postings else 0
    )
    high_demand = matching_estimate >= 200
    demand_word = "high" if high_demand else "moderate"

    role_text = (
        f"{(request.get('role') or '')} {(plan.get('query') or '')} "
        f"{' '.join(plan.get('title_variants') or [])}"
    ).lower()
    # Only senior/lead/staff/principal count as senior-level; junior does not.
    seniority = (request.get("seniority") or "").strip()
    specialised = (
        any(tok in role_text for tok in SENIOR_LEVEL)
        or seniority.lower() in SENIOR_LEVEL
    )
    base_reason = (
        f"about {matching_estimate} matching postings ({demand_word} demand; "
        f"estimated from Adzuna total count {adzuna_total}, as {n_relevant} of "
        f"{len(postings)} checked matched the role) — "
        f"the role {'is' if specialised else 'is not'} senior-level."
    )
    # Too few postings to judge the market: never "Favourable".
    if n_relevant < 10:
        outlook = "Hard to fill"
        outlook_reason = (
            f"Too few relevant postings ({n_relevant}) to judge the market "
            f"reliably (Adzuna total count {adzuna_total}); "
            f"treat as hard to fill."
        )
    elif high_demand and specialised:
        outlook = "Hard to fill"
        outlook_reason = base_reason
    elif high_demand:
        outlook = "Competitive"
        outlook_reason = base_reason
    elif specialised:
        outlook = "Competitive"
        outlook_reason = base_reason
    else:
        outlook = "Favourable"
        outlook_reason = base_reason

    # Python-computed sentence that must appear in the summary in BOTH the
    # template and the LLM path. Y = Adzuna total count of the original search.
    if n_broadened:
        analysed_sentence = f"Analysed {n_relevant} postings, including broader searches."
    elif adzuna_total and n_relevant < len(postings):
        analysed_sentence = (
            f"Checked {len(postings)} of {adzuna_total} search results; "
            f"{n_relevant} matched the role."
        )
    elif adzuna_total and adzuna_total >= n_relevant:
        analysed_sentence = f"Analysed {n_relevant} of {adzuna_total} matching postings."
    else:
        analysed_sentence = f"Analysed {n_relevant} postings."

    # Insight specifications: Python template text + Python confidence +
    # Python posting count. One Gemini call (below) may override title/text
    # but never confidence or posting count, and never invents a number.
    insight_specs = [
        (
            "Demand volume",
            f"{n_relevant} relevant posting(s) across {n_employers} distinct "
            f"employer(s) — "
            f"{'a thin pool: broaden the title or location.' if n_relevant < 10 else 'move quickly: this is an active market.' if recency >= 50 and n_relevant >= 30 else 'fewer than a quarter of postings were posted in the last 14 days — a slow-moving market: do not expect fast movement.' if recency < 25 else 'a steady flow: not especially fast, not stalled.'}"
            + (
                " Hiring is spread across many employers — no single employer dominates."
                if n_relevant and top_employer_share < 0.10
                else ""
            ),
            _confidence_demand(n_relevant, n_employers),
            n_relevant,
        ),
        (
            "Pay disclosure",
            f"{disclosing} of {n_relevant} relevant posting(s) disclose actual pay ({pay['disclosing_pct']}%) — "
            f"{'budget around the median band above.' if disclosing >= 5 else 'treat any band as indicative: few postings disclose pay.'}",
            _confidence_pay(disclosing, n_relevant, spread_ratio),
            disclosing,
        ),
        (
            "Skills signal",
            f"{len(skills)} distinct skill(s) identified, counted once per posting with variants merged — {skills_comment}",
            _confidence_skills(n_relevant, 0.0 if thin_skills else top_share),
            n_relevant,
        ),
        (
            "Recency",
            (
                "No relevant postings to measure recency."
                if n_relevant == 0
                else f"{recency}% of relevant postings were posted within the last 14 days — "
                f"{'a fresh market: expect listings to move fast.' if recency >= 50 else 'most listings are older than 14 days.'}"
            ),
            _confidence_demand(n_relevant, n_employers),
            n_relevant,
        ),
    ]

    # Recommendations (computed in Python). Seniority is part of the recommended title.
    role_raw = (request.get("role") or plan.get("query") or "the role").strip()
    job_title = f"{seniority} {role_raw}".strip() if seniority else role_raw
    job_title = job_title.title()
    based_on = f"based on {pay['disclosing']} disclosing posting(s)"
    if pay["median"] is not None:
        lo = pay["middle_50"][0]
        hi = pay["middle_50"][1]
        salary_band = (
            f"{currency} {lo:,.0f} - {hi:,.0f} per year (median {currency} {pay['median']:,.0f}, {based_on})"
            if lo is not None and hi is not None
            else f"{currency} {pay['median']:,.0f} per year median ({based_on})"
        )
    else:
        salary_band = f"{currency}: no reliable pay data (too few postings disclosing actual salary)."

    # --- Fix #4: ONE Gemini call writes the summary + 3-4 insights. --------
    # Python passes every number as a fact; the model must not invent any.
    # Python sets confidence and posting_count on every insight.
    location_str = request.get("location") or plan.get("location") or "unspecified"
    template_summary = (
        f"The market for {job_title} in {location_str} "
        f"{analysed_sentence} "
        f"({n_original} from the original title, {n_broadened} from broadened searches). "
        f"{'Pay data is limited.' if disclosing < 5 else f'The median salary is about {format_money(pay["median"], currency)} per year.'} "
        f"Hiring outlook: {outlook}."
    )
    summary = template_summary
    insight_texts: list[tuple[str, str]] = []
    # With no postings, skip the narrative model entirely and write a plain
    # Python summary; no salary or skill advice is given.
    if n_relevant > 0:
        try:
            narrative_llm = model.get_llm(structured=NarrativeOut)
            top_skills_str = ", ".join(top_skills[:10]) or "none extracted"
            assumptions = "; ".join(run_notes[-6:]) or "none noted"
            prompt = (
                "You write the narrative of a talent-market brief for a recruiter "
                "to share with a client.\n\n"
                "STRICT RULE: every number below was pre-computed in Python. Use "
                "them exactly as stated. Do NOT invent any number, posting count, "
                "salary, employer, skill, or percentage. Never state posting counts "
                "or totals (e.g. 'X of Y postings', 'N postings fetched') — Python "
                "inserts the 'Analysed X ...' sentence itself. If a fact is "
                "unavailable, "
                'write "not available".\n\n'
                "Every insight is about job postings and the hiring market — "
                "never about individual candidates.\n\n"
                "Computed facts:\n"
                f"- Role: {request.get('role') or 'not specified'}; "
                f"location: {request.get('location') or 'not specified'}\n"
                f"- Relevant postings: {n_relevant} of {len(postings)} fetched "
                f"({n_original} from the original title search, {n_broadened} added "
                f"by broadened retries).\n"
                f"- Recency: {recency}% posted within the last 14 days.\n"
                f"- Top employers: {employers}\n"
                f"- Estimated postings matching the role in this market: about "
                f"{matching_estimate}.\n"
                f"- Pay (annual, {currency}): median {format_money(pay['median'], currency)}, middle 50% "
                f"[{format_money(pay['middle_50'][0], currency)}, {format_money(pay['middle_50'][1], currency)}], "
                f"{pay['disclosing_pct']}% of postings disclose actual pay "
                f"(predicted salaries excluded).\n"
                f"- Skills (counted once per posting, variants merged, from Adzuna "
                f"description snippets only → undercounts the real market): "
                f"{top_skills_str}\n"
                f"- Hiring outlook: {outlook} — {outlook_reason}\n"
                f"- Assumptions noted this run: {assumptions}\n\n"
                "Write:\n"
                "1. \"summary\": exactly one sentence a recruiter can forward to a "
                "client. Say 'advertised salary', never what candidates expect. Do "
                "not tell the client to hurry.\n"
                "2. \"insights\": exactly 4, in this order — (1) demand: how hard or "
                "fast to hire; (2) pay: what salary to budget; (3) skills: what to "
                "source and screen for; (4) recency: how fresh the market is. One "
                "actionable sentence per insight telling the recruiter what to DO.\n\n"
                "Posting counts and confidence levels are set by Python — write only "
                "title and text for each insight. Demand and recency insight text "
                "are set by Python — write only title and text for pay and skills."
            )
            out = narrative_llm.invoke(prompt)
            llm_summary = re.split(
                r"(?<=[.!?])\s+(?=[A-Z])", (out.summary or "").strip()
            )[0]
            if llm_summary:
                # Python guarantees the analysed-postings sentence is present even
                # when the LLM supplies the summary wording.
                if analysed_sentence not in llm_summary:
                    summary = llm_summary + " " + analysed_sentence
                else:
                    summary = llm_summary
            else:
                summary = template_summary
            insight_texts = [
                (it.title or "", it.text or "") for it in (out.insights or [])[:4]
            ]
        except Exception as exc:  # narrative call failed — template takes over, noted
            run_notes.append(
                f"The AI summary call failed ({exc}), so this brief uses the "
                f"template summary instead."
            )
    else:
        summary = (
            f"No postings were found for '{request.get('role') or 'the role'}' "
            f"in '{location_str}'. Adzuna returned {adzuna_total} total "
            f"result(s) for the original search; after {retry_count} "
            f"broadened search(es) there are still no relevant postings. "
            f"Try a broader role title, a different location, or relax the "
            f"seniority filter."
        )

    # Python guarantees the skewness callout in the summary in BOTH the
    # template and the LLM path.
    if skewed:
        skew_clause = f" Results are skewed by {skewed_employer} ({top_employer_share:.0%} of postings)."
        if skew_clause not in summary:
            summary += skew_clause

    # Assemble insights: LLM title/text may override pay (index 1) and skills
    # (index 2) only. Demand (0) and recency (3) text always come from Python;
    # confidence + posting count are always Python-set for every insight.
    insights = []
    for i, (title, ttext, conf, count) in enumerate(insight_specs):
        ttl, text = title, ttext
        weak_skills = i == 2 and bool(skills) and (top_share < 0.10 or thin_skills)  # keep the honest Python text
        if i < len(insight_texts) and i in (1, 2) and not weak_skills:
            if insight_texts[i][0]:
                ttl = insight_texts[i][0]
            if insight_texts[i][1]:
                text = insight_texts[i][1]
        insights.append(Insight(title=ttl, text=text, confidence=conf, posting_count=count))

    if n_relevant == 0:
        insights = [
            Insight(title=x.title, text="No relevant postings, so there is no data.",
                    confidence="Low", posting_count=0)
            for x in insights
        ]

    # Python guarantees the skewness callout in the skills insight even when
    # the LLM replaced the skills text (index 2 is the LLM-overridden one).
    if skewed:
        old = insights[2]
        suffix = (
            f" Results are skewed by {skewed_employer} "
            f"({top_employer_share:.0%} of postings), so skill counts reflect "
            f"that employer's stack."
        )
        insights[2] = Insight(
            title=old.title, text=old.text + suffix,
            confidence=old.confidence, posting_count=old.posting_count,
        )

    if state.get("fetch_error") and not postings:
        summary = (
            "Job data could not be fetched, so this brief says nothing about "
            "the market. Please run the search again later."
        )
        outlook_reason = (
            "No data: the job search failed. This is not a real market reading."
        )
        for i, ins in enumerate(insights):
            insights[i] = Insight(
                title=ins.title, text="No data: the job search failed.",
                confidence="Low", posting_count=0,
            )

    brief = Brief(
        summary=summary,
        insights=insights,
        demand=Demand(
            relevant_postings=n_relevant,
            fetched_total=len(postings),
            from_original_title=n_original,
            from_broadened=n_broadened,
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
    employers_text = ", ".join(
        f"{e.get('employer')} ({e.get('count')})" for e in (d.get("top_employers") or [])
    )
    lines.append(f"- Top employers: {employers_text or 'none'}")
    lines.append(f"- From original title: {d.get('from_original_title', 0)}")
    lines.append(f"- From broadened searches: {d.get('from_broadened', 0)}")
    lines.append("\n## Pay\n")
    pay = brief.get("pay", {}) or {}
    currency = pay.get("currency", "")
    lines.append(f"- Median: {format_money(pay.get('median'), currency)}")
    m50 = pay.get("middle_50") or []
    lo = format_money(m50[0], currency) if len(m50) > 0 else "n/a"
    hi = format_money(m50[1], currency) if len(m50) > 1 else "n/a"
    lines.append(f"- Middle 50% (q1-q3): {lo} - {hi}")
    lines.append(f"- % of postings disclosing pay: {pay.get('disclosing_pct')}%")
    lines.append(f"- Currency: {currency}")
    lines.append(f"- Period: {pay.get('period')}")
    lines.append("\n## Skills (counted once per posting, variants merged)\n")
    n_relevant = (brief.get("demand") or {}).get("relevant_postings") or 0
    skills_items = list((brief.get("skills") or {}).items())
    # Markdown shows the top 10 skills; JSON keeps all of them.
    for skill, count in skills_items[:10]:
        pct = count / n_relevant * 100 if n_relevant else 0.0
        lines.append(f"- {skill}: {count} of {n_relevant} ({pct:.0f}%)")
    if len(skills_items) > 10:
        lines.append(f"- ...and {len(skills_items) - 10} more skills (full list in the JSON brief).")
    lines.append("\n## Recommendations\n")
    rec = brief.get("recommendations", {}) or {}
    lines.append(f"- Job title: {rec.get('job_title')}")
    lines.append(f"- Salary band: {rec.get('salary_band')}")
    rec_skills = ", ".join(rec.get("top_skills") or [])
    lines.append(f"- Top skills: {rec_skills or 'no reliable skill signal in these postings'}")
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
