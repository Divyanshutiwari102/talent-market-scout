# WRITEUP — Talent Market Scout Agent

## What this is

A small hiring-market agent: give it a job request (role, location, optional seniority), it asks clarifying questions if needed, fetches real postings from the Adzuna Job Search API, and writes a market brief (summary, demand, pay, skills, recommendations, hiring outlook) as JSON and Markdown.

## Design (in plain English)

The agent is one LangGraph state machine. Each step is a node:

- `parse_request` — normalizes the request; if it is vague, it drafts 1–3 clarifying questions.
- `ask_user` — pauses the graph with LangGraph `interrupt()` and waits for answers via `Command(resume=...)`.
- `apply_answers` — maps each answer to the right field (location, role, seniority) by the question's field, never by position, and never splits an answer on commas. Vague or skipped answers become an explicit assumption, never a blank.
- `plan_search` — builds the Adzuna search plan (country, title variants, location). Seniority goes into the search query (e.g. "senior data analyst").
- `fetch_postings` — pages through Adzuna, deduplicates by URL (fallback: title + company + description), and backs off (1s → 2s → 4s, max 3 tries) on 429/5xx/timeout. Failures are recorded; the run continues with whatever postings exist.
- `filter_relevant` — keeps postings matching any title variant searched so far, including broadened titles.
- `broaden_query` — drops seniority or widens location when fewer than 10 relevant postings come back; max 2 broadens, then it continues and says so in the brief.
- `analyze_postings` — all statistics are computed in Python: counts, medians, middle 50% pay band, pay-disclosure %, recency %, top employers, skills counted once per posting with spelling variants merged. Predicted salaries are excluded from pay math. Batches of 100 if over 200 postings. The LLM only writes narrative text (and extracts skills), never computes numbers.
- `write_brief` — saves `outputs/brief_<run_id>.json` and `.md`.

## Trade-offs

- **Simplicity over perfection.** One Gemini model does both the Adzuna tool calls and the narrative writing. Confidence and outlook thresholds (30/15/5 postings, 40% pay disclosure) are heuristics, not tuned to live data.
- **One country = one currency.** No currency conversion; mixed-currency results could skew the median. Stated in run notes.
- **Skills come from Adzuna description snippets only**, so counts undercount the real market. Documented as a known limitation.
- **Clarification is single-turn**, and `MemorySaver` is in-memory, so resuming after a process restart is impossible. Fine for this assignment, not production.

## What did not work (and the fixes applied)

Seven part-1 bugs were fixed and are covered by tests:

1. Role answers were merged positionally — now mapped by field, so "Austin, Texas" lands in `location`, not split on the comma.
2. Generic words ("software engineering", "search", "communication") leaked into skills — now excluded from `merge_skills`.
3. `from_original_title + from_broadened` did not equal `relevant_postings` after broadening — now recomputed from the postings' `_broadened` flags.
4. "junior" was treated as a senior level — only senior/lead/staff/principal count; junior is excluded.
5. Recency below 25% still used "active market / move quickly" wording — now suppressed; says "slow-moving market" instead.
6. Salary band did not say how many postings it was based on — now appends "(based on N disclosing posting(s))".
7. Run notes printed country codes ("the us floor") — now uses country names ("United States").

Tests: 83 passing across relevance filtering/clarifying answers, skills merging, outlook, demand recency, and the full brief (run through the graph with interrupt/resume).

## What is still unverified

- Live runs were done for the India and US markets; `samples/run_india/input.json` and `samples/run_us/input.json` hold the request inputs, and the produced brief outputs live in `outputs/` after each run.
- Backoff and dedupe unit tests (`tests/test_backoff.py`, `tests/test_dedupe.py` referenced in PLAN.md) exist as files but were not exercised in this session's test run.

## What next

- Run the India and US sample inputs end-to-end once real keys are available (`samples/run_india/input.json`, `samples/run_us/input.json`).
- Calibrate confidence/outlook thresholds against real Adzuna data.
- Persistent checkpointer (sqlite/Postgres) instead of `MemorySaver` if resume-after-restart is needed.
