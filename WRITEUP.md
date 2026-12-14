# Talent Market Scout Agent: Write-up

## What it does
Takes a hiring request, asks up to 3 questions if it is unclear, fetches job
postings from Adzuna, and writes a market brief in JSON and Markdown.

## Design
A LangGraph state machine:
parse request -> ask user (only if unclear) -> plan search -> fetch postings ->
filter -> broaden and retry (at most twice) -> analyse -> write brief.

- The graph pauses with `interrupt()` and resumes with `Command(resume=...)`.
- Python calculates all statistics. Gemini reads the request, extracts skills
  and writes part of the text.
- Demand and recency text come from Python, so they match the numbers.

## Choices and trade-offs
- Adzuna's estimated salaries are left out of pay figures. Fewer data points,
  but only salaries stated in postings.
- One currency per country, with no conversion.
- Hiring outlook uses two simple signals: estimated matching postings (200 or more means
  high demand) and seniority. It does not measure talent supply.
- Memory is in-process, so a paused run is lost if the program stops.

## What went wrong and what I learned
Tests passed while real reports were still wrong. Live runs showed that:
- Answering "Software" to "Engineer" dropped the word "Engineer".
- "Senior" was ignored in the search.
- One employer (23 of 50 postings) shaped the whole skills list.
- Some fixes changed only the fallback text, not the text users saw.

I now check real output, and test the full graph, not only single functions.

## Limitations
- Adzuna gives short description snippets, so skills are undercounted.
- The skill signal can be very weak. In that case the brief shows Low
  confidence and recommends no skills.
- Top employers can include staffing agencies; they are not filtered out.
- Text written by Gemini is not fully checked by code.
- Only the first few result pages are analysed (samples used 3).

## What I would do next
- Fetch full job descriptions where allowed.
- Tune thresholds with more real searches.
- Save paused runs to a database.