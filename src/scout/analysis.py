"""Pure-Python statistics for the Talent Market Scout Agent.

Every number here is computed in Python, never by the LLM (per CLAUDE.md /
PLAN.md). The LLM only writes narrative text and extracts skills.
"""

from __future__ import annotations

from statistics import median
from typing import Any

import math

from . import tools


# Salary band thresholds (heuristic, stated as assumption in run notes).
HOURLY_TOP = 100.0      # below -> treated as an hourly rate
MONTHLY_TOP = 10000.0   # below -> treated as a monthly rate
HOURS_PER_YEAR = 40 * 52  # 2080


def normalize_salary(
    salary_min: Any, salary_max: Any
) -> tuple[float | None, float | None, str | None]:
    """Normalize salary bounds to annual, treating 0 as missing.

    Returns ``(min, max, assumption)`` where ``assumption`` is a short
    human-readable string when an hourly/monthly assumption was applied,
    else ``None``.

    Rules (all stated assumptions):
      * salary == 0 or missing -> treated as missing (None)
      * max value < 100        -> hourly rate, annualized at 40 h/week x 52 wk
      * 100 <= max < 10000     -> monthly rate, annualized x 12
      * otherwise              -> assumed annual (no assumption)
    """
    assumption = None

    def clean(v: Any) -> float | None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if f == 0 or f is None else f

    mn, mx = clean(salary_min), clean(salary_max)
    if mn is None and mx is None:
        return None, None, None

    top = max(v for v in (mn, mx) if v is not None)
    if top < HOURLY_TOP:
        factor = HOURS_PER_YEAR
        assumption = "salary treated as hourly and annualized at 40 h/week x 52 weeks"
    elif top < MONTHLY_TOP:
        factor = 12.0
        assumption = "salary treated as monthly and annualized x 12"
    else:
        factor = 1.0
        assumption = None  # annual; nothing to state

    def scale(v: float | None) -> float | None:
        return None if v is None else v * factor

    return scale(mn), scale(mx), assumption


def salary_midpoint(salary_min: Any, salary_max: Any) -> float | None:
    """Midpoint of normalized salary bounds; either bound alone is used as-is."""
    mn, mx, _ = normalize_salary(salary_min, salary_max)
    if mn is not None and mx is not None:
        return (mn + mx) / 2.0
    return mn if mn is not None else mx


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; values must be non-empty."""
    ordered = sorted(values)
    rank = int(math.ceil(q / 100.0 * len(ordered))) - 1
    rank = max(0, min(rank, len(ordered) - 1))
    return ordered[rank]


def pay_stats(relevant: list[dict[str, Any]]) -> dict[str, Any]:
    """Median, middle 50, disclosing % using actual (non-predicted) salaries only.

    Salary 0 is treated as missing. Hourly/monthly values are annualized with a
    stated assumption recorded in the returned ``assumptions`` set.
    """
    actual: list[float] = []
    assumptions: set[str] = set()
    for p in relevant:
        if not tools._has_actual_salary(p):
            continue  # predicted salaries excluded from pay statistics
        mid = salary_midpoint(p.get("salary_min"), p.get("salary_max"))
        _mn, _mx, assumption = normalize_salary(p.get("salary_min"), p.get("salary_max"))
        if assumption:
            assumptions.add(assumption)
        if mid is not None:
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
        "assumptions": sorted(assumptions),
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
            if canon and canon not in seen:
                seen.add(canon)
                counts[canon] = counts.get(canon, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
