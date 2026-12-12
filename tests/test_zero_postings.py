"""Full-graph run where Adzuna returns 0 postings: broaden retries still change
the search (same title/whole country, then related title/whole country), the
outlook is Hard to fill, and the brief uses a plain zero-postings summary with
no narrative model call.
"""

from langchain_core.messages import AIMessage

from src.scout import model, tools
from src.scout.graph import build_graph
from src.scout.state import ParseRequestOut


class ZeroAdzuna:
    """Fake adzuna_search that always returns 0 postings."""

    def __init__(self):
        self.calls = []

    def invoke(self, args):
        self.calls.append(dict(args))
        return {
            "count": 0,
            "pages_fetched": 1,
            "after_dedupe": 0,
            "results": [],
        }


class FakeLLM:
    """Records every prompt; parse succeeds, fetch always calls adzuna_search."""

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
            ambiguous=False,
            questions=[],
            normalized={"role": "quantum computing engineer", "location": "patna"},
        )


def test_zero_postings_retries_change_search_hard_to_fill_plain_summary(monkeypatch):
    shared = FakeLLM()
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: shared)
    recorder = ZeroAdzuna()
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-zero"}}
    state = {"request": {"raw": "Quantum Computing Engineer, Patna"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()

    calls = recorder.calls
    # Exactly 3 searches (initial + 2 broaden retries).
    assert len(calls) == 3
    assert model.ADZUNA_TOOL_CALLS == 3
    pairs = [(c.get("query"), c.get("location")) for c in calls]
    assert len(set(pairs)) == 3, f"all 3 searches must differ; got {pairs}"
    # Retry 1: same title, whole country.
    assert calls[0].get("query") == calls[1].get("query") == "quantum computing engineer"
    assert calls[0].get("location") == "patna" and calls[1].get("location") == ""
    # Retry 2: related/shorter title, whole country.
    assert calls[2].get("location") == ""
    assert calls[2].get("query") != calls[1].get("query")

    # No postings: no narrative model call, plain summary, Hard to fill outlook.
    brief = snap.values.get("brief")
    assert brief is not None
    assert brief["demand"]["relevant_postings"] == 0
    assert brief["demand"]["from_original_title"] == 0
    assert brief["demand"]["from_broadened"] == 0
    assert brief["hiring_outlook"]["label"] == "Hard to fill"
    assert "Too few relevant postings" in brief["hiring_outlook"]["reason"]
    assert "No postings were found" in brief["summary"]
    assert "Gemini narrative call failed" not in " ".join(brief["run_notes"])
    # Original request untouched; coverage note since 0 relevant.
    notes = " ".join(snap.values.get("run_notes", []))
    assert "Coverage note" in notes
    assert snap.values.get("retry_count") == 2
    assert snap.values.get("search_broadened") is True
    assert snap.values.get("request", {}).get("role") == "quantum computing engineer"
