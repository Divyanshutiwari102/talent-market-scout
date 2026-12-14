"""Pure-Python statistics for the Talent Market Scout Agent.

Every number here is computed in Python, never by the LLM (per CLAUDE.md /
PLAN.md). The LLM only writes narrative text and extracts skills.
"""

from __future__ import annotations

from statistics import median
from typing import Any

import math

from . import tools


# Assumed currency per country (Adzuna docs don't confirm per-country
# currency; one country = one currency is an assumption, stated in run notes).
COUNTRY_CURRENCY: dict[str, str] = {"us": "USD", "in": "INR", "gb": "GBP", "au": "AUD", "ca": "CAD",
                                    "de": "EUR", "fr": "EUR", "nl": "EUR", "sg": "SGD"}

# Country codes -> human-readable names, so run notes say "India" not "in".
COUNTRY_NAMES: dict[str, str] = {
    "us": "United States",
    "in": "India",
    "gb": "United Kingdom",
    "au": "Australia",
    "ca": "Canada",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "sg": "Singapore",
}


def currency_for(country: str) -> str:
    return COUNTRY_CURRENCY.get(str(country).lower(), f"{str(country).upper()} (assumption)")


def country_name(country: str) -> str:
    """Human-readable country name for a country code."""
    return COUNTRY_NAMES.get(str(country).lower(), str(country).upper())


def format_money(amount: float | None, currency: str) -> str:
    """Format a Python-computed amount as ``INR 1,000,000`` — no decimals.

    ``amount`` is already computed in Python (midpoint of actual, non-predicted
    salaries); ``currency`` is the one currency for the market. Returns a plain
    phrase when no amount is available.
    """
    if amount is None:
        return "no pay data"
    return f"{currency} {int(round(amount)):,}"


# Per-country "implausibly low" annual floors (assumptions, stated in run
# notes). Adzuna salaries are treated as ANNUAL — no hourly/monthly guessing
# from currency-blind limits. A full-time salary below its country's floor is
# excluded from pay statistics and counted instead ("excluded_low_count").
COUNTRY_FLOOR: dict[str, float] = {
    "us": 20_000.0,   # USD per year (assumption)
    "in": 240_000.0,  # INR per year (assumption)
    "gb": 20_000.0,   # GBP per year (assumption)
}
DEFAULT_FLOOR = 20_000.0


def salary_midpoint(salary_min: Any, salary_max: Any) -> float | None:
    """Midpoint of salary bounds, treated as annual and used raw.

    Either bound alone is used as-is; 0 or missing is treated as None.
    No hourly/monthly annualization is ever applied (currency-blind limits
    cannot be trusted).
    """

    def clean(v: Any) -> float | None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if f == 0 or f is None else f

    mn, mx = clean(salary_min), clean(salary_max)
    if mn is None and mx is None:
        return None
    if mn is None:
        return mx
    if mx is None:
        return mn
    return (mn + mx) / 2.0


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; values must be non-empty."""
    ordered = sorted(values)
    rank = int(math.ceil(q / 100.0 * len(ordered))) - 1
    rank = max(0, min(rank, len(ordered) - 1))
    return ordered[rank]


def pay_stats(
    relevant: list[dict[str, Any]], country: str = "us"
) -> dict[str, Any]:
    """Median, middle 50, disclosing % using actual (non-predicted) salaries only.

    Salaries are treated as ANNUAL (no hourly/monthly guessing). Values below
    the per-country floor are implausible for that country's market: they are
    excluded from pay statistics and counted under ``excluded_low_count`` so
    run notes can state the assumption.

    Returns ``median``, ``middle_50``, ``disclosing_pct``, ``currency``,
    ``floor`` (the country floor applied), ``disclosing`` (count of postings
    disclosing actual pay), ``excluded_low_count`` and ``assumptions``.
    """
    floor = COUNTRY_FLOOR.get(str(country).lower(), DEFAULT_FLOOR)
    currency = currency_for(country)
    actual: list[float] = []
    excluded_low: list[float] = []
    assumptions: list[str] = [
        f"Adzuna salaries treated as annual ({country} -> {currency}); "
        f"per-country floor assumption: {floor:,.0f} {currency}/year minimum"
    ]
    for p in relevant:
        if not tools._has_actual_salary(p):
            continue  # predicted salaries excluded from pay statistics
        mid = salary_midpoint(p.get("salary_min"), p.get("salary_max"))
        if mid is None:
            continue
        if mid < floor:
            excluded_low.append(mid)
            continue
        actual.append(mid)

    n_relevant = len(relevant)
    if actual:
        med = median(actual)
        q1 = _percentile(actual, 25)
        q3 = _percentile(actual, 75)
        disclosing_pct = len(actual) / n_relevant * 100 if n_relevant else 0.0
    else:
        med = q1 = q3 = None
        disclosing_pct = 0.0

    return {
        "median": med,
        "middle_50": [q1, q3],
        "disclosing_pct": round(disclosing_pct, 1),
        "disclosing": len(actual),
        "currency": currency,
        "floor": floor,
        "excluded_low_count": len(excluded_low),
        "assumptions": assumptions,
    }


def recency_pct(relevant: list[dict[str, Any]]) -> float:
    """% of relevant postings posted within 14 days (parsed from `created`)."""
    from datetime import datetime, timedelta, timezone

    cutoff = datetime.now(timezone.utc) - timedelta(days=14)
    recent = 0
    total = 0
    for p in relevant:
        created = p.get("created")
        if not created:
            continue
        total += 1
        try:
            dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt >= cutoff:
            recent += 1
    return round(recent / total * 100, 1) if total else 0.0


def top_employers(relevant: list[dict[str, Any]], limit: int = 5) -> list[dict]:
    """Top employers by count from ``company.display_name``."""
    counts: dict[str, int] = {}
    for p in relevant:
        name = (p.get("company", {}).get("display_name") or "unknown").strip()
        counts[name] = counts.get(name, 0) + 1
    return [
        {"employer": k, "count": v}
        for k, v in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    ]


# ---------------------------------------------------------------------------
# Skills: spelling-variant merging, counted once per posting
# -------------------------------------------------------------------------__

_SKILL_VARIANTS: dict[str, str] = {
    "js": "javascript", "javascript": "javascript",
    "ts": "typescript", "typescript": "typescript",
    "py": "python", "python3": "python", "python": "python",
    "ml": "machine learning", "machine learning": "machine learning",
    "ai": "artificial intelligence", "artificial intelligence": "artificial intelligence",
    "nosql": "nosql",
    "postgres": "postgresql", "postgresql": "postgresql",
    "reactjs": "react", "react.js": "react", "react": "react",
    "nodejs": "node.js", "node.js": "node.js", "node": "node.js",
    "cpp": "c++", "c++": "c++",
    "c#": "c#", "csharp": "c#",
    "sql": "sql",
    "aws": "aws",
    "azure": "azure",
    "gcp": "gcp",
    "docker": "docker",
    "kubernetes": "kubernetes", "k8s": "kubernetes",
    "git": "git",
    "excel": "excel",
    "tableau": "tableau",
    "power bi": "power bi", "powerbi": "power bi",
}


# Generic, non-concrete words that are not actionable skills. These are
# excluded from the skills section even when the LLM extracts them.
GENERIC_SKILL_WORDS: set[str] = {
    "software engineering",
    "software development",
    "web development",
    "search",
    "communication",
    "teamwork",
    "problem solving",
    "problem-solving",
    "leadership",
    "time management",
    "critical thinking",
    "collaboration",
    "fast-paced",
    "detail-oriented",
    "self-starter",
    "hard worker",
}


def canonize_skill(skill: str) -> str:
    """Merge spelling variants to a canonical skill name."""
    s = (skill or "").strip().lower()
    return _SKILL_VARIANTS.get(s, s) if s else ""


def merge_skills(per_posting_skills: list[list[str]]) -> dict[str, int]:
    """Count each canonical skill once per posting, variants merged.

    ``per_posting_skills[i]`` is the list of skills extracted for posting ``i``.
    Returns ``{canonical_skill: posting_count}`` sorted by count desc.
    """
    counts: dict[str, int] = {}
    for skills in per_posting_skills:
        seen: set[str] = set()
        for raw in skills or []:
            canon = canonize_skill(raw)
            if not canon or canon in GENERIC_SKILL_WORDS:
                continue
            if canon not in seen:
                seen.add(canon)
                counts[canon] = counts.get(canon, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
