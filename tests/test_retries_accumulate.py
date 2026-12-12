"""Fix #1: retries ADD to earlier postings and dedupe, never replace them.

The brief must say how many postings came from the original title and how
many from broadened searches.
"""

from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.scout import model, tools
from src.scout.graph import build_graph
from src.scout.state import ParseRequestOut


class RecordingAdzuna:
    """Fake adzuna_search tool: one distinct posting per search call."""

    def __init__(self):
        self.calls = []

    def invoke(self, args):
        self.calls.append(dict(args))
        idx = len(self.calls) - 1
        titles = ["Data Analyst", "Business Analyst", "Analytics Manager"]
        return {
            "count": 2,
            "pages_fetched": 1,
            "after_dedupe": 1,
            "results": [
                {
                    "redirect_url": f"https://x.com/{idx + 1}",
                    "title": titles[idx],
                    "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"},
                    "salary_min": 600000,
                    "salary_max": 800000,
                    "salary_is_predicted": "0",
                }
            ],
        }


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, input):
        self.calls.append(input)
        if isinstance(input, list):  # fetch_postings: [HumanMessage]
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "adzuna_search",
                    "args": {"query": "ignored", "location": "ignored", "country": "in"},
                    "id": "tc1",
                }],
            )
        return ParseRequestOut(
            ambiguous=False, questions=[],
            normalized={"role": "data analyst", "location": "bangalore"},
        )


def test_retries_add_and_dedupe_brief_reports_original_vs_broadened(monkeypatch):
    shared = FakeLLM()
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: shared)
    recorder = RecordingAdzuna()
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-accum"}}
    state = {"request": {"raw": "Data Analyst, Bangalore"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()

    # Exactly 3 searches (initial + 2 broaden retries), none lost.
    assert len(recorder.calls) == 3
    assert model.ADZUNA_TOOL_CALLS == 3
    pairs = [(c.get("query"), c.get("location")) for c in recorder.calls]
    assert len(set(pairs)) == 3, f"all 3 searches must differ; got {pairs}"

    # Postings accumulate across retries and are deduped: all 3 survive.
    postings = snap.values.get("postings", [])
    assert len(postings) == 3, f"expected 3 accumulated postings, got {len(postings)}"
    assert [p["title"] for p in postings] == ["Data Analyst", "Business Analyst", "Analytics Manager"]

    # Brief attributes postings to original title vs broadened searches.
    brief = snap.values.get("brief")
    assert brief is not None
    assert brief["demand"]["from_original_title"] == 1
    assert brief["demand"]["from_broadened"] == 1
    # Relevant postings: Data Analyst matches the original title variant; Business
    # Analyst matches the broadened retry-2 variant; Analytics Manager matches
    # neither.
    assert brief["demand"]["relevant_postings"] == 2

    # Original request untouched; coverage note since < 10 relevant.
    assert snap.values.get("request", {}).get("role") == "data analyst"
    assert snap.values.get("retry_count") == 2
    assert snap.values.get("search_broadened") is True
    notes = " ".join(snap.values.get("run_notes", []))
    assert "Coverage note" in notes
    assert "original title search" in notes and "broadened searches" in notes
