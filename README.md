# Talent Market Scout Agent

A recruiter-facing market brief agent: give it a hiring request (role, location, optional seniority, remote/on-site, currency), it asks clarifying questions if the request is ambiguous, fetches real job postings from the Adzuna Job Search API, and writes a short market brief (JSON + Markdown) for a client.

## What it does

1. **Parse** the request — extracts role, location, seniority, remote/on-site, currency.
2. **Clarify** if ambiguous — 1–3 questions (pause via LangGraph `interrupt()`), answered on resume with `Command(resume=...)`.
3. **Plan the search** — picks country, title variants, location, pagination.
4. **Fetch postings** from Adzuna (paginated, deduplicated, exponential backoff on 429/5xx/timeout; never crashes).
5. **Filter** postings to relevant ones (keyword match vs title variants).
6. **Broaden and refetch** if under 10 relevant postings (max 2 broadens, then continue and say so in the brief).
7. **Analyze** — Python-only statistics; skills are extracted in batches of 100.
8. **Write brief** — `outputs/brief_<run_id>.json` and `outputs/brief_<run_id>.md`, named by unique run_id so runs never clobber each other.

### Brief contents

- Summary (2–3 sentences)
- Insights, each with confidence High/Medium/Low and posting count
- Demand: relevant posting count, recency (% posted within 14 days), top employers
- Pay: median and middle 50%, % of postings disclosing pay, one currency and period (predicted salaries excluded)
- Skills: counted once per posting, spelling variants merged (python/python3, JS → javascript, etc.)
- Recommendations: job title, salary band (says how many disclosing postings it's based on), top skills (skills appearing in ≥ 3 postings)
- Hiring outlook: Favourable / Competitive / Hard to fill, with one-line reason
- Run notes: questions and answers, postings analysed, assumptions

## Setup (Windows)

### 1. Clone and enter the folder

```powershell
git clone <repo-url>
cd talent-market-scout
```

### 2. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy the example and fill in your keys:

```powershell
copy .env.example .env
```

Then edit `.env` with your real keys. `.env` is gitignored and must never be committed:

```
GOOGLE_API_KEY=your-google-ai-studio-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
ADZUNA_APP_ID=your_app_id        # from https://developer.adzuna.com/signup
ADZUNA_APP_KEY=your_app_key
ADZUNA_COUNTRY=us
ADZUNA_MAX_PAGES=3
```

## Running

```powershell
python -m src.scout.main "Data Analyst, Bangalore"
```

If the request is ambiguous, the CLI prints clarifying questions and reads your answers from the terminal, then resumes automatically. Brief files land in `outputs/` with a unique run id in the filename.

Run the tests:

```powershell
pytest -q
```

Web UI (handles the clarification pause in the browser):

```bash
streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate` and use `cp .env.example .env`. Python 3.10+.

## Code layout and coverage

`graph.py` wires the graph, `nodes.py` holds intake and search nodes, `titles.py` matches job titles, `brief.py` builds the brief, `analysis.py` computes statistics and `tools.py` calls Adzuna.

Supported countries: India, US, UK, Australia, Canada, Germany, France, Netherlands, Singapore. For a location the model places elsewhere, no search is run and the brief says so.

## Confidence thresholds

| Insight | High | Low | Medium | Why |
|---|---|---|---|---|
| Demand, recency | 30+ postings and 4+ employers | under 10 postings | otherwise | under 10 is also the broaden trigger |
| Pay | 15+ disclosing, 40%+ disclose, q3/q1 at most 3 | under 5 disclosing | otherwise | few or widely spread salaries are weak evidence |
| Skills | 20+ postings, top skill 30%+ | under 5 postings, or top skill under 10% | otherwise | snippets undercount, so demand a clear leader |

## Graph flow

```
parse_request → (ambiguous?) ask_user [interrupt → resume with answers]
   → plan_search → fetch_postings → filter_relevant
   → (< 10 relevant and retries < 2?) broaden_query → fetch_postings
   → analyze_postings → write_brief → END
```

Conditional edges: (1) clarify or skip, (2) enough postings or broaden/refetch (max 2 retries). `retry_count` only counts broadening steps — Adzuna backoff retries never count toward the limit.

## Choices

- **LLM:** Gemini, model name read from `.env` (`GEMINI_MODEL`). Key via `GOOGLE_API_KEY` (`GEMINI_API_KEY` fallback).
- **Graph:** LangGraph `StateGraph` with a typed state (`ScoutState`, `TypedDict`) and `MemorySaver` checkpointer.
- **Adzuna:** exposed as a LangChain `@tool` bound to the model; dedupe by `redirect_url`, falling back to title+company+description triples (location is deliberately not part of the key).
- **Structured output:** Pydantic models via `with_structured_output(schema=..., method="json_schema")`.
- **Numbers:** all statistics computed in Python; the LLM only writes narrative text and extracts skills.
- **Salary:** treated as annual only; no hourly/monthly conversion is ever attempted (currency-blind limits can't be trusted). `salary_is_predicted` is excluded from pay statistics.

## Assumptions (claims limited to what the code does)

- One country maps to one currency (us = USD, in = INR, gb = GBP); no currency conversion is done.
- Salaries below a per-country yearly floor are treated as implausible and left out of pay figures.
- Relevance is a Python keyword match against `search_plan` title variants — close titles are kept (e.g. "Senior Data Analyst" matches "data analyst", "Sr." counts as "Senior").
- Skills are extracted in batches of 100 postings.
- Only full-time postings are searched.
- No skill is recommended when the signal is weak (top skill under 10% of postings, or under 5 postings in a set of 20 or more).
- The hiring outlook is a demand-side proxy only: an estimate of matching postings (Adzuna total count × share of checked postings that match the role) of 200 or more signals high demand; senior/lead/staff/principal roles count as specialised. It is not a supply-side read.

## Known limitations

- Adzuna returns only a truncated description snippet, so skill counts undercount the real market — documented in run notes/brief.
- `salary_is_predicted` salaries are excluded from pay statistics, which can shrink the disclosing-postings base.
- Missing salary fields or tiny samples produce low-confidence sections; the brief still completes.
- `MemorySaver` is in-memory only — resuming an interrupted run after a process restart is not possible.
- Clarification is single-turn: once answers are resumed, no further questions are asked in that run.
- Confidence and outlook thresholds are simple rules I chose — not tuned against live Adzuna data.

## Never committed (enforced by `.gitignore`)

`.env`, `.cache/`, `outputs/`, `CLAUDE.md`, `PLAN.md`, `*.pdf`, `__pycache__/`, `*.py[cod]`.
