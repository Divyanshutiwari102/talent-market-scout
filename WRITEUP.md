# Talent Market Scout Agent: Write-up

## Architecture
A LangGraph `StateGraph`: parse_request, (ask_user, apply_answers), plan_search, fetch_postings, filter_relevant, (broaden_query loop, at most 2), analyze_postings, write_brief. Both required decisions are conditional edges.

State (`ScoutState`) is grouped by stage: the request and clarification fields (`request`, `clarification_needed`, `questions`, `answers`, `qa_pairs`); the search (`search_plan`, `postings`, `relevant_postings`, `retry_count`, `search_broadened`); results (`brief`, `output_paths`); and honesty fields (`coverage_note`, `fetch_error`, `run_notes`).

Python computes every statistic. The model reads the request, proposes extra wordings of the job title when calling the Adzuna tool, extracts skills and writes part of the text. Python fixes location and country, and rejects wordings that share no word with the title.

## Human-in-the-loop
`ask_user` calls `interrupt()` with 1-3 questions, each tagged with the field it fills. `MemorySaver` keeps the paused thread, and `Command(resume=answers)` continues it in the CLI or web UI. The node re-runs from its start on resume, so it does nothing before the interrupt. A vague answer becomes a stated assumption.

## Failure modes
- Adzuna returns short description snippets, so skill counts are far too low and can mislead.
- Relevance is a title keyword match: it can drop valid synonyms or keep neighbouring jobs.
- Hiring outlook uses posting volume and seniority only. It does not measure talent supply.
- One currency per country, no conversion, salaries assumed annual.
- A vague answer is not asked again.
- Text written by the model is not fully checked against the numbers.
- A paused run is lost if the process stops.

Early on, tests passed while live briefs were wrong (for example "Senior" was ignored), so I now check real output and test the whole graph.

## What's next
Full job descriptions where allowed, parallel skill batches with `Send`, plan approval as a second pause, a persistent checkpointer, and thresholds tuned on more real searches.
