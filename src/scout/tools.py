"""Adzuna Job Search API wrapped as a LangChain ``@tool``.

Reads ``ADZUNA_APP_ID`` / ``ADZUNA_APP_KEY`` / ``ADZUNA_COUNTRY`` / ``ADZUNA_MAX_PAGES``
from the environment (via ``python-dotenv``). Credentials are never printed.

Design notes (per PLAN.md step 2):
- The LLM only chooses the search query/location via this tool call.
- Python loops pages (50 per page, up to ``ADZUNA_MAX_PAGES``, target 250) — we
  never spend one LLM call per page.
- Timeout + exponential backoff (1s -> 2s -> 4s) on 429/5xx, max 3 tries per
  page. Backoff is per-request and never counts as a broadening retry.
- ``salary_period`` and ``include_salary_details`` are NOT sent (not in the
  current Adzuna docs).
- Results are deduplicated by ``redirect_url`` (fallback title+company+location).
- Successful responses are cached in ``.cache/`` (gitignored). Cache keys are
  hashes of (country, page, query, location) — never app_id/app_key.
- ``API_CALL_COUNT`` tracks every real HTTP attempt (including failed retries).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50
TARGET_COUNT = 250
MAX_RETRIES = 3
BACKOFF_SECONDS = [1, 2, 4]
REQUEST_TIMEOUT = 20
CACHE_DIR = Path(".cache")

# Module-level counter: every real HTTP attempt (including retries).
API_CALL_COUNT = 0


def redact(text: str) -> str:
    """Hide API credentials that HTTP libraries put into error messages."""
    return re.sub(r"(app_id|app_key|key)=[^&\s'\"]+", r"\1=***", str(text))


def max_days_old() -> int:
    """Date range of the search, in days."""
    try:
        return int(os.getenv("ADZUNA_MAX_DAYS_OLD", "60"))
    except ValueError:
        return 60


def _cache_key(country: str, page: int, query: str, location: str) -> str:
    """Cache key — never includes app_id or app_key."""
    raw = f"{country}|{page}|{query}|{location}|{max_days_old()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _cache_path(country: str, page: int, query: str, location: str) -> Path:
    d = CACHE_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_cache_key(country, page, query, location)}.json"


def _read_cache(country: str, page: int, query: str, location: str) -> dict[str, Any] | None:
    p = _cache_path(country, page, query, location)
    # Cached responses expire after a day so "recent" stays true.
    if p.exists() and time.time() - p.stat().st_mtime < 86400:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _write_cache(country: str, page: int, query: str, location: str, data: dict[str, Any]) -> None:
    p = _cache_path(country, page, query, location)
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _is_predicted(posting: dict[str, Any]) -> bool:
    """salary_is_predicted may be string "0"/"1" or a bool.

    The string "0" must NOT count as predicted (i.e. not true).
    """
    v = posting.get("salary_is_predicted")
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def _has_actual_salary(posting: dict[str, Any]) -> bool:
    """Disclosed salary excludes predicted ones."""
    if _is_predicted(posting):
        return False
    return bool(posting.get("salary_min") or posting.get("salary_max"))


def _fetch_page(
    country: str,
    page: int,
    query: str,
    location: str,
    retries: int = MAX_RETRIES,
) -> dict[str, Any]:
    """Fetch a single page with timeout + exponential backoff.

    Retries (and sleeps) only on 429/5xx/timeout. Every real HTTP attempt —
    including failed retries — increments :data:`API_CALL_COUNT`. Cache hits do
    not make a real call and are not counted.
    """
    global API_CALL_COUNT
    url = ADZUNA_BASE.format(country=country, page=page)
    params = {
        "app_id": os.getenv("ADZUNA_APP_ID", ""),
        "app_key": os.getenv("ADZUNA_APP_KEY", ""),
        "what": query,
        "where": location,
        "results_per_page": RESULTS_PER_PAGE,
        "full_time": 1,
        "max_days_old": max_days_old(),
    }
    last_error: str | None = None
    for attempt in range(retries):
        cached = _read_cache(country, page, query, location)
        if cached is not None:
            return cached
        API_CALL_COUNT += 1
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < retries - 1:
                time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
                continue
            raise
        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {resp.status_code}"
            if attempt < retries - 1:
                time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
                continue
            resp.raise_for_status()
        resp.raise_for_status()
        data = resp.json()
        _write_cache(country, page, query, location, data)
        return data
    raise RuntimeError(f"Adzuna fetch failed after {retries} attempts: {last_error}")


@tool
def adzuna_search(
    query: str,
    location: str,
    country: str | None = None,
    max_results: int = TARGET_COUNT,
) -> dict[str, Any]:
    """Search Adzuna for jobs matching ``query``/``location`` with pagination.

    ``country`` is a tool argument (later set by the search plan); ``ADZUNA_COUNTRY``
    is only the default for this script. Pagination is capped by ``ADZUNA_MAX_PAGES``
    so we protect the quota.

    Returns a dict::

        {
          "query", "location", "country",      # what was searched
          "count",                              # Adzuna's total count (unverified proxy)
          "fetched",                            # raw postings fetched across pages
          "pages_fetched",                      # pages requested
          "after_dedupe",                       # postings after dedupe
          "api_calls",                          # real HTTP attempts this run
          "results",                            # deduped posting dicts
        }

    Never sends ``salary_period`` or ``include_salary_details``.
    """
    global API_CALL_COUNT
    calls_before = API_CALL_COUNT
    ctry = country or os.getenv("ADZUNA_COUNTRY", "us")
    try:
        max_pages = int(os.getenv("ADZUNA_MAX_PAGES", "1"))
    except ValueError:
        max_pages = 1

    all_postings: list[dict[str, Any]] = []
    page = 1
    total_count = 0
    pages_fetched = 0
    partial_error = None
    while pages_fetched < max_pages and len(all_postings) < max_results:
        try:
            data = _fetch_page(ctry, page, query, location)
        except Exception as exc:
            if page == 1:
                raise RuntimeError(redact(exc)) from None
            partial_error = redact(exc)  # keep the pages already fetched
            break
        total_count = data.get("count", 0)
        results = data.get("results", []) or []
        all_postings.extend(results)
        pages_fetched += 1
        if not results or len(results) < RESULTS_PER_PAGE:
            break
        page += 1
    deduped = _dedupe(all_postings)
    return {
        "query": query,
        "location": location,
        "country": ctry,
        "count": total_count,
        "fetched": len(all_postings),
        "pages_fetched": pages_fetched,
        "after_dedupe": len(deduped),
        "api_calls": API_CALL_COUNT - calls_before,
        "results": deduped,
        "partial_error": partial_error,
    }


def _dedupe(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicates.

    A posting is a duplicate if EITHER its ``redirect_url`` matches an already-seen
    URL, OR its title+company+description matches an already-seen triple — the same
    job advertised in several locations counts once (location is deliberately not
    part of the key).
    """
    seen_urls: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for p in postings:
        url = (p.get("redirect_url") or "").strip().lower()
        triple = (
            (p.get("title") or "").strip().lower(),
            (p.get("company", {}).get("display_name") or "").strip().lower(),
            (p.get("description") or "").strip().lower(),
        )
        if url and url in seen_urls:
            continue
        if triple in seen_triples:
            continue
        if url:
            seen_urls.add(url)
        seen_triples.add(triple)
        out.append(p)
    return out
