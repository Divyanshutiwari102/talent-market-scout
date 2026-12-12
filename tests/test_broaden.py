"""Broadening: each retry sends a DIFFERENT search; all 3 queries differ."""

from langchain_core.messages import AIMessage

from src.scout import model, tools
from src.scout.graph import build_graph
from src.scout.state import ParseRequestOut


class RecordingAdzuna:
    """Fake adzuna_search tool that records the args it is invoked with."""
    def __init__(self):
        self.calls = []

    def invoke(self, args):
        self.calls.append(dict(args))
        return {
            "count": 2,
            "pages_fetched": 1,
            "after_dedupe": 1,
            "results": [
                {
                    "redirect_url": "https://x.com/1",
                    "title": "Data Analyst",
                    "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"},
                    "salary_min": 800000,
                    "salary_max": 1000000,
                    "salary_is_predicted": "0",
                }
            ],
        }


class FakeLLM:
    """Records every prompt; always triggers one adzuna_search tool call."""

    def __init__(self):
        self.calls = []  # raw invoke inputs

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
        return ParseRequestOut(ambiguous=False, questions=[], normalized={"role": "data analyst", "location": "bangalore"})


def test_three_searches_all_differ_for_data_analyst_bangalore(monkeypatch):
    holder = {}
    shared = FakeLLM()
    holder["llm"] = shared

    def factory(tools=None, structured=None):
        return shared

    monkeypatch.setattr(model, "get_llm", factory)
    recorder = RecordingAdzuna()
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-broaden"}}
    state = {"request": {"raw": "Data Analyst, Bangalore"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()
    calls = recorder.calls
    assert len(calls) == 3, f"expected 3 adzuna searches (initial + 2 retries), got {len(calls)}"
    pairs = [(c.get("query"), c.get("location")) for c in calls]
    assert len(set(pairs)) == 3, f"all 3 searches must differ; got {pairs}"
    # The LLM really receives the broadened plan: prompt 2 uses a broadened title,
    # prompt 3 uses the widened (nationwide) location.
    fetch_prompts = [str(c) for c in holder["llm"].calls if isinstance(c, list)]
    assert len(fetch_prompts) == 3
    # Retry 1: same title, whole country.
    assert "data analyst" in fetch_prompts[1]
    assert "jobs in , country in" in fetch_prompts[1]
    # Retry 2: shorter/related title, whole country.
    assert "business analyst" in fetch_prompts[2]
    assert "jobs in , country in" in fetch_prompts[2]
    # retry_count reached 2; original request untouched (only the plan changes).
    assert snap.values.get("retry_count") == 2
    assert snap.values.get("search_broadened") is True
    assert snap.values.get("request", {}).get("role") == "data analyst"
    # With 1 relevant posting each time we exhaust retries and get a coverage note.
    notes = " ".join(snap.values.get("run_notes", []))
    assert "Coverage note" in notes
