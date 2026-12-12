"""Run "Data Analyst, Bangalore" through the Adzuna tool directly (no LLM).

Run from the repo root: ``python scripts/run_demo.py``.

Requires ``ADZUNA_APP_ID`` and ``ADZUNA_APP_KEY`` in ``.env`` — exits with a
clear error if either is missing. Never prints credentials. Uses at most
``ADZUNA_MAX_PAGES`` pages (default 1) to protect the quota.

Prints: real API calls made this run, total count, fetched, after dedupe, how
many have actual (non-predicted) salary, how many salaries are predicted,
average description length, and 5 sample titles.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

from src.scout.tools import TARGET_COUNT, API_CALL_COUNT, adzuna_search


def _require_keys() -> None:
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        sys.stderr.write(
            "Error: ADZUNA_APP_ID and ADZUNA_APP_KEY must be set in .env "
            "(copy .env.example and fill in your keys). Credentials are never printed.\n"
        )
        sys.exit(2)


def _summarize(payload: dict) -> None:
    results = payload.get("results", [])
    predicted = sum(1 for r in results if _is_predicted(r))
    disclosed = sum(1 for r in results if _has_actual_salary(r))
    desc_lens = [len(r.get("description") or "") for r in results]
    avg_desc = sum(desc_lens) / len(desc_lens) if desc_lens else 0.0
    titles = [r.get("title") or "(no title)" for r in results][:5]

    print(f"Real API calls this run: {payload.get('api_calls')}")
    print(
        f"Query: {payload.get('query')} | "
        f"Location: {payload.get('location')} | "
        f"Country: {payload.get('country')}"
    )
    print(f"Adzuna total count: {payload.get('count')}")
    print(
        f"Fetched (raw pages): {payload.get('fetched')} "
        f"across {payload.get('pages_fetched')} page(s)"
    )
    print(f"After dedupe: {payload.get('after_dedupe')}")
    print(f"Postings with actual salary disclosed (excl. predicted): {disclosed}")
    print(f"Salaries that are predicted (excluded from pay stats): {predicted}")
    print(f"Average description length: {avg_desc:.1f} chars")
    print("5 sample titles:")
    for t in titles:
        print(f"  - {t}")


def _is_predicted(posting: dict) -> bool:
    v = posting.get("salary_is_predicted")
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def _has_actual_salary(posting: dict) -> bool:
    if _is_predicted(posting):
        return False
    return bool(posting.get("salary_min") or posting.get("salary_max"))


def main() -> None:
    load_dotenv()
    _require_keys()

    # Bangalore is in India; country is an explicit tool argument here.
    payload = adzuna_search.invoke(
        {
            "query": "Data Analyst",
            "location": "Bangalore",
            "country": "in",
            "max_results": TARGET_COUNT,
        }
    )
    _summarize(payload)


if __name__ == "__main__":
    main()
