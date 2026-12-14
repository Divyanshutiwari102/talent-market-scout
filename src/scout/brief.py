"""Analysis and brief: statistics, confidence, Markdown and JSON output."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from . import model, analysis
from .analysis import format_money
from .state import ScoutState, BatchSkills, Brief, Demand, Pay, Insight, Recommendations, HiringOutlook, NarrativeOut
from .titles import (  # noqa: F401
    SENIOR_LEVEL,
)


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
        if n_broadened > n_original:
            analysed_sentence += " Most of them fall outside the exact request."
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
        if (state.get("search_plan") or {}).get("unsupported"):
            summary = (
                "Job data for this location is not supported yet, so no search was "
                "run and this brief says nothing about the market."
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
    if (state.get("search_plan") or {}).get("unsupported") and brief:
        run_notes = [n for n in run_notes
                     if not n.startswith(("Assumption:", "Coverage note:", "Search plan:"))]
        brief = {**brief, "run_notes": run_notes}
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

