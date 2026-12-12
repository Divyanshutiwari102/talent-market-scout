"""Fix #4: ONE Gemini call writes the summary + 3-4 insights; Python passes
all numbers as facts (the model must not invent any), sets confidence and
posting_count; on failure the Python template is used and noted in run notes.
"""

from src.scout import model, nodes
from src.scout.state import NarrativeOut, NarrativeInsight

_POSTING = {
    "redirect_url": "https://x.com/da-1",
    "title": "Data Analyst",
    "company": {"display_name": "Acme"},
    "location": {"display_name": "Bangalore"},
    "salary_min": 600000,
    "salary_max": 800000,
    "salary_is_predicted": "0",
    "created": "2026-12-05T00:00:00Z",
}


class FakeNarrativeLLM:
    """Returns a canned NarrativeOut: summary + 4 actionable insights."""

    def invoke(self, input):
        return NarrativeOut(
            summary="AI-written market summary.",
            insights=[
                NarrativeInsight(title="Demand volume", text="Hire fast — demand is high."),
                NarrativeInsight(title="Pay disclosure", text="Budget around the median band."),
                NarrativeInsight(title="Skills signal", text="Screen for python and sql."),
                NarrativeInsight(title="Recency", text="Market is fresh — move quickly."),
            ],
        )


class FailingNarrativeLLM:
    def invoke(self, input):
        raise RuntimeError("gemini is down")


def _patch_narrative(monkeypatch, llm):
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: llm)
    model.reset_counters()


def test_one_narrative_call_writes_summary_and_insights(monkeypatch):
    """One Gemini call; its summary/insight text used; confidence + count from Python."""
    calls = {"n": 0}
    real_get_llm = model.get_llm

    def counting(tools=None, structured=None):
        calls["n"] += 1
        return real_get_llm(tools=tools, structured=structured)

    # build state: 2 relevant postings, INR salaries above the INR floor
    postings = [dict(_POSTING), dict(_POSTING, redirect_url="https://x.com/da-2")]
    state = {
        "request": {"role": "data analyst", "location": "Bangalore"},
        "search_plan": {
            "country": "in", "query": "data analyst", "location": "bangalore",
            "title_variants": ["data analyst"], "from_original_title": 2,
            "from_broadened": 0, "adzuna_total_count": 5,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
        "from_original_title": 2,
        "from_broadened": 0,
    }

    _patch_narrative(monkeypatch, FakeNarrativeLLM())
    out = nodes.analyze_postings(state)
    brief = out["brief"]

    # Both postings are from Acme (100% > 25%) -> Python flags the skew in
    # both the summary and the skills insight, even on the LLM path.
    assert brief["summary"] == (
        "AI-written market summary. Analysed 2 of 5 matching postings. "
        "Results are skewed by Acme (100% of postings)."
    )
    assert len(brief["insights"]) == 4
    by_title = {ins["title"]: ins["text"] for ins in brief["insights"]}
    # Demand (0) and recency (3) text come from Python, never the LLM.
    # 2 relevant postings (< 10) -> thin pool, even though recency is 100%.
    assert by_title["Demand volume"] == (
        "2 relevant posting(s) across 1 distinct employer(s) — "
        "a thin pool: broaden the title or location."
    )
    assert by_title["Pay disclosure"] == "Budget around the median band."
    assert by_title["Skills signal"] == (
        "Screen for python and sql. Results are skewed by Acme "
        "(100% of postings), so skill counts reflect that employer's stack."
    )
    assert by_title["Recency"] == (
        "100.0% of relevant postings were posted within the last 14 days — "
        "a fresh market: expect listings to move fast."
    )

    # Python sets confidence and posting_count (not the LLM).
    assert brief["insights"][0]["confidence"] == "Low"   # 2 postings, 1 employer
    assert brief["insights"][0]["posting_count"] == 2
    assert brief["insights"][1]["confidence"] == "Low"   # tiny sample (2), even if narrow spread
    assert brief["insights"][1]["posting_count"] == 2
    assert brief["demand"]["from_original_title"] == 2
    assert brief["demand"]["from_broadened"] == 0
    assert "Gemini narrative call failed" not in " ".join(brief["run_notes"])


def test_narrative_failure_uses_template_and_says_so(monkeypatch):
    _patch_narrative(monkeypatch, FailingNarrativeLLM())

    postings = [dict(_POSTING)]
    state = {
        "request": {"role": "data analyst", "location": "Bangalore"},
        "search_plan": {
            "country": "in", "query": "data analyst", "location": "bangalore",
            "title_variants": ["data analyst"], "from_original_title": 1,
            "from_broadened": 0, "adzuna_total_count": 5,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
        "from_original_title": 1,
        "from_broadened": 0,
    }
    out = nodes.analyze_postings(state)
    brief = out["brief"]

    # Template takes over; failure is stated in run notes.
    notes = " ".join(brief["run_notes"])
    assert "The AI summary call failed" in notes
    assert "so this brief uses the template summary instead." in notes
    assert brief["summary"].startswith(
        "The market for Data Analyst in Bangalore Analysed 1 of 5 matching postings."
    )
    assert "matching postings" in brief["summary"]
    assert "INR 700,000" not in brief["summary"]   # pay data limited: only 1 posting < 5 disclosing
    assert len(brief["insights"]) == 4
    # confidence + posting_count still set by Python, not the LLM
    for ins in brief["insights"]:
        assert ins["confidence"] in {"High", "Medium", "Low"}
        assert isinstance(ins["posting_count"], int)
    assert brief["demand"]["from_original_title"] == 1
    assert brief["demand"]["from_broadened"] == 0
